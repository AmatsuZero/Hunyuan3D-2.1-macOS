import Foundation
import MLX

/// Paint AutoencoderKL decoder for the existing FP16 MLX bundles.
public struct PaintVAEDecoder {
    private let parameters: PaintVAEParameters

    public init(safetensors: URL, config: URL) throws {
        parameters = try PaintVAEParameters(safetensors: safetensors, config: config, component: .decoder)
    }

    /// Accepts scaled FP16 NCHW latents from the scheduler and returns raw FP16 NHWC pixels.
    public func decode(latents: MLXArray, chunkSize: Int = 1) throws -> MLXArray {
        let latentChannels = PaintVAEParameters.latentChannels
        guard latents.ndim == 4, latents.dtype == .float16, latents.dim(0) > 0,
              latents.dim(1) == latentChannels, latents.dim(2) > 0, latents.dim(3) > 0,
              chunkSize > 0 else {
            throw RuntimeError.invalidInput("Paint VAE expects a nonempty FP16 NCHW latent batch")
        }
        let count = latents.dim(0)
        let step = min(count, chunkSize)
        var chunks: [MLXArray] = []
        for start in stride(from: 0, to: count, by: step) {
            let input = latents[start ..< min(start + step, count)]
            let unscaled = (input / parameters.scalingFactor).transposed(0, 2, 3, 1)
            let pixels = try decodePixels(unscaled)
            eval(pixels)
            chunks.append(pixels)
        }
        return chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
    }

    /// Converts decoded NHWC pixels to RGB8 using the Paint pipeline's clamp and rounding.
    public static func rgb8(_ decoded: MLXArray) -> MLXArray {
        let normalized = decoded.asType(.float32) / Float(2) + Float(0.5)
        return round(clip(normalized, min: Float(0), max: Float(1)) * Float(255)).asType(.uint8)
    }

    private func decodePixels(_ input: MLXArray) throws -> MLXArray {
        let channels = Array(PaintVAEParameters.channels.reversed())
        var value = try parameters.conv("post_quant_conv", input, outputChannels: PaintVAEParameters.latentChannels,
                                        kernel: 1, padding: 0)
        value = try parameters.conv("decoder.conv_in", value, outputChannels: channels[0])
        value = try parameters.midBlock("decoder.mid_block", value)
        for (block, width) in channels.enumerated() {
            let name = "decoder.up_blocks.\(block)"
            for layer in 0..<3 {
                value = try parameters.residual("\(name).resnets.\(layer)", value, outputChannels: width)
            }
            if block < channels.count - 1 {
                value = repeated(repeated(value, count: 2, axis: 1), count: 2, axis: 2)
                value = try parameters.conv(name + ".upsamplers.0.conv", value, outputChannels: width)
            }
        }
        return try parameters.conv("decoder.conv_out", parameters.outputActivation("decoder.conv_norm_out", value),
                                   outputChannels: 3)
    }
}
