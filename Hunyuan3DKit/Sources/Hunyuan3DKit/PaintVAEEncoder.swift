import Foundation
import MLX

/// Deterministic Paint conditioning encoder for the existing FP16 VAE bundles.
/// The weights use OHWI convolutions and OI attention projections.
public struct PaintVAEEncoder {
    private let parameters: PaintVAEParameters

    public init(safetensors: URL, config: URL) throws {
        parameters = try PaintVAEParameters(safetensors: safetensors, config: config, component: .encoder)
    }

    /// Encode one 512×512 RGB8 view at a time and return the scaled FP16 mean in NCHW order.
    public func encode(rgb: MLXArray) throws -> MLXArray {
        guard rgb.ndim == 4, rgb.dtype == .uint8, rgb.dim(0) > 0,
              rgb.shape.dropFirst().elementsEqual([512, 512, 3]) else {
            throw RuntimeError.invalidInput("Paint VAE expects a nonempty batch of 512×512 RGB8 views")
        }
        var latents: [MLXArray] = []
        for index in 0..<rgb.dim(0) {
            let pixels = rgb[index ..< (index + 1)].asType(.float32)
            let normalized = ((pixels / Float(255) - Float(0.5)) * Float(2)).asType(.float16)
            let moments = try encodeMoments(normalized)
            let latent = (moments[.ellipsis, ..<PaintVAEParameters.latentChannels]
                          * parameters.scalingFactor).transposed(0, 3, 1, 2)
            eval(latent)
            latents.append(latent)
        }
        return latents.count == 1 ? latents[0] : concatenated(latents, axis: 0)
    }

    private func encodeMoments(_ input: MLXArray) throws -> MLXArray {
        let channels = PaintVAEParameters.channels
        var value = try parameters.conv("encoder.conv_in", input, outputChannels: channels[0])
        for (block, width) in channels.enumerated() {
            let name = "encoder.down_blocks.\(block)"
            for layer in 0..<2 {
                value = try parameters.residual("\(name).resnets.\(layer)", value, outputChannels: width)
            }
            if block < channels.count - 1 {
                let paddedInput = padded(value, widths: [0, [0, 1], [0, 1], 0])
                value = try parameters.conv("\(name).downsamplers.0.conv", paddedInput, outputChannels: width,
                                            stride: 2, padding: 0)
            }
        }
        value = try parameters.midBlock("encoder.mid_block", value)
        let moments = 2 * PaintVAEParameters.latentChannels
        value = try parameters.conv("encoder.conv_out", parameters.outputActivation("encoder.conv_norm_out", value),
                                    outputChannels: moments)
        return try parameters.conv("quant_conv", value, outputChannels: moments, kernel: 1, padding: 0)
    }
}
