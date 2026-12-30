import CryptoKit
import Foundation
import MLX

struct PaintVAEParameters {
    enum Component: String {
        case encoder, decoder

        var projection: String {
            switch self {
            case .encoder: "quant_conv"
            case .decoder: "post_quant_conv"
            }
        }
    }

    private struct Config: Decodable {
        let in_channels: Int
        let out_channels: Int
        let latent_channels: Int
        let block_out_channels: [Int]
        let layers_per_block: Int
        let norm_num_groups: Int
        let act_fn: String
        let mid_block_add_attention: Bool?
        let scaling_factor: Float?
    }

    static let channels = [128, 256, 512, 512]
    private static let groupCount = 32
    static let latentChannels = 4
    private let weights: [String: MLXArray]
    let scalingFactor: Float
    private let normPower: NormPower?

    init(safetensors: URL, config: URL, component: Component) throws {
        let configData = try Data(contentsOf: config)
        let model = try JSONDecoder().decode(Config.self, from: configData)
        let scale = model.scaling_factor ?? 0.18215
        guard model.in_channels == 3, model.out_channels == 3, model.latent_channels == Self.latentChannels,
              model.block_out_channels == Self.channels, model.layers_per_block == 2,
              model.norm_num_groups == Self.groupCount, model.act_fn == "silu",
              model.mid_block_add_attention != false, scale.isFinite, scale > 0 else {
            throw RuntimeError.invalidInput("Unsupported Paint VAE configuration")
        }
        let (arrays, metadata) = try loadArraysAndMetadata(url: safetensors)
        let configHash = SHA256.hash(data: configData).map { String(format: "%02x", $0) }.joined()
        guard let schema = metadata["schema"],
              ["hy3d-paint-vae-mlx-v1", "hy3d-paint-vae-\(component.rawValue)-mlx-v1"].contains(schema),
              metadata["layout"] == "conv2d=OHWI;linear=OI;norm=channels;activation=silu",
              metadata["config_sha256"] == configHash, metadata["dtype"] == "float16",
              metadata["parameter_count"].flatMap(Int.init) == arrays.count else {
            throw RuntimeError.invalidInput("Paint VAE bundle metadata does not match its config or FP16 format")
        }
        weights = arrays.filter {
            $0.key.hasPrefix(component.rawValue + ".") || $0.key.hasPrefix(component.projection + ".")
        }
        guard !weights.isEmpty else {
            throw RuntimeError.invalidInput("Missing Paint VAE \(component.rawValue) weights")
        }
        normPower = component == .encoder ? try NormPower() : nil
        scalingFactor = scale
        eval(Array(weights.values))
    }

    func midBlock(_ name: String, _ input: MLXArray) throws -> MLXArray {
        let channels = input.dim(3)
        var value = try residual(name + ".resnets.0", input, outputChannels: channels)
        value = try midAttention(name + ".attentions.0", value)
        return try residual(name + ".resnets.1", value, outputChannels: channels)
    }

    func outputActivation(_ name: String, _ input: MLXArray) throws -> MLXArray {
        try activate(groupNorm(name, input))
    }

    func residual(_ name: String, _ input: MLXArray, outputChannels: Int) throws -> MLXArray {
        let first = try conv(name + ".conv1", outputActivation(name + ".norm1", input), outputChannels: outputChannels)
        let second = try conv(name + ".conv2", outputActivation(name + ".norm2", first), outputChannels: outputChannels)
        let shortcut = input.dim(3) == outputChannels ? input :
            try conv(name + ".conv_shortcut", input, outputChannels: outputChannels, kernel: 1, padding: 0)
        return second + shortcut
    }

    private func midAttention(_ name: String, _ input: MLXArray) throws -> MLXArray {
        let channels = input.dim(3)
        let tokens = try groupNorm(name + ".group_norm", input)
            .reshaped(input.dim(0), input.dim(1) * input.dim(2), channels)
        let query = try project(name + ".query", tokens, channels: channels)
        let key = try project(name + ".key", tokens, channels: channels)
        let value = try project(name + ".value", tokens, channels: channels)
        let scores = matmul(query, key.transposed(0, 2, 1)) * (1 / Float(channels).squareRoot())
        let merge = matmul(softmax(scores, axis: -1, precise: true), value)
        let output = try project(name + ".proj_attn", merge, channels: channels)
        return input + output.reshaped(input.shape)
    }

    private func project(_ name: String, _ input: MLXArray, channels: Int) throws -> MLXArray {
        let weight = try tensor(name + ".weight", shape: [channels, channels])
        let bias = try tensor(name + ".bias", shape: [channels])
        return matmul(input, weight.T) + bias
    }

    func conv(_ name: String, _ input: MLXArray, outputChannels: Int, kernel: Int = 3,
              stride: Int = 1, padding: Int = 1) throws -> MLXArray {
        let weight = try tensor(name + ".weight", shape: [outputChannels, kernel, kernel, input.dim(3)])
        let bias = try tensor(name + ".bias", shape: [outputChannels]).reshaped(1, 1, 1, -1)
        return conv2d(input, weight, stride: IntOrPair(stride), padding: IntOrPair(padding)) + bias
    }

    private func groupNorm(_ name: String, _ input: MLXArray) throws -> MLXArray {
        let channels = input.dim(3)
        let weight = try tensor(name + ".weight", shape: [channels]).asType(.float32).reshaped(1, 1, 1, -1)
        let bias = try tensor(name + ".bias", shape: [channels]).asType(.float32).reshaped(1, 1, 1, -1)
        let groups = Self.groupCount
        let grouped = input.asType(.float32).reshaped(input.dim(0), input.dim(1), input.dim(2), groups, channels / groups)
        let axes = [1, 2, 4]
        let centered = grouped - grouped.mean(axes: axes, keepDims: true)
        let squared = try normPower?.apply(centered) ?? centered.square()
        let variance = squared.mean(axes: axes, keepDims: true)
        let normalized = (centered * rsqrt(variance + Float(1e-6))).reshaped(input.shape)
        return (normalized * weight + bias).asType(.float16)
    }

    private func activate(_ input: MLXArray) -> MLXArray {
        input * sigmoid(input)
    }

    private func tensor(_ name: String, shape: [Int]) throws -> MLXArray {
        guard let value = weights[name] else { throw RuntimeError.missingTensor(name) }
        guard value.shape == shape, value.dtype == .float16 else {
            throw RuntimeError.invalidInput("Invalid shape or dtype for Paint VAE tensor \(name)")
        }
        return value
    }
}
