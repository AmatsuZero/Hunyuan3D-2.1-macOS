import Foundation
import MLX
import MLXNN

/// Common down, middle and up topology of the Paint reference and denoising networks.
struct PaintUNet {
    private let weightsForStage: (String) -> ModelWeights
    private let materializeStages: Bool
    var alignSequentialQuality = false

    init(weights: ModelWeights) {
        weightsForStage = { _ in weights }
        materializeStages = false
    }

    init(streaming tensors: [String: MLXArray], fusedDenseBias: Bool, affineBits: Int? = nil) throws {
        var stageWeights: [String: [String: MLXArray]] = [:]
        for (name, tensor) in tensors {
            guard let delimiter = name.firstIndex(of: ".") else {
                throw RuntimeError.invalidInput("Invalid Paint UNet tensor name \(name)")
            }
            stageWeights[String(name[..<delimiter]), default: [:]][name] = tensor
        }
        // Each stage consumes its lazy weight arrays. Evaluation detaches them
        // from the activations before the next stage uses its own weights.
        weightsForStage = { stage in
            ModelWeights(tensors: stageWeights.removeValue(forKey: stage) ?? [:],
                         affineBits: affineBits, fusedDenseBias: fusedDenseBias)
        }
        materializeStages = true
    }

    func forward(
        sample: MLXArray, timestep: MLXArray,
        transform: (String, ModelWeights, MLXArray) throws -> MLXArray
    ) throws -> MLXArray {
        // The scalar timestep is shared by all CFG branches. Preserve the batched
        // FP16 matrix dimensions while evaluating image features one branch at a time.
        let rows = alignSequentialQuality ? 3 * sample.dim(0) : sample.dim(0)
        let frequencies = exp(-Float(Foundation.log(10_000.0)) * arange(160, dtype: .float32) / Float(160))
        let angles = broadcast(timestep.reshaped(-1), to: [rows]).asType(.float32)
            .expandedDimensions(axis: 1) * frequencies
        let embedding = concatenated([cos(angles), sin(angles)], axis: -1).asType(sample.dtype)
        let time = weightsForStage("time_embedding").scoped(to: "time_embedding")
        let firstTime = try time.linear("linear_1", embedding)
        let timeHidden = silu(firstTime)
        let temb = try time.linear("linear_2", timeHidden)
        let resnetTime = silu(temb)
        finishStage(resnetTime)

        var hidden = try conv("conv_in", sample.transposed(0, 2, 3, 1), weights: weightsForStage("conv_in"))
        finishStage(hidden)
        var skips = [hidden]
        for level in 0 ..< 4 {
            let prefix = "down_block_\(level)"
            let weights = weightsForStage(prefix)
            for layer in 0 ..< 2 {
                hidden = try residual("\(prefix).resnets.\(layer)", hidden, time: resnetTime, weights: weights)
                if level < 3 {
                    hidden = try spatialTransformer("\(prefix).attentions.\(layer)",
                                                    key: "down_\(level)_\(layer)_0", hidden,
                                                    weights: weights, transform: transform)
                }
                skips.append(hidden)
            }
            if level < 3 {
                hidden = try conv(prefix + ".downsample.conv", hidden, weights: weights, stride: 2)
                skips.append(hidden)
            }
            finishStage(hidden)
        }

        hidden = try residual("mid_resnet_0", hidden, time: resnetTime, weights: weightsForStage("mid_resnet_0"))
        finishStage(hidden)
        hidden = try spatialTransformer("mid_attn", key: "mid_0_0", hidden,
                                        weights: weightsForStage("mid_attn"), transform: transform)
        finishStage(hidden)
        hidden = try residual("mid_resnet_1", hidden, time: resnetTime, weights: weightsForStage("mid_resnet_1"))
        finishStage(hidden)

        for level in 0 ..< 4 {
            let prefix = "up_block_\(level)"
            let weights = weightsForStage(prefix)
            for layer in 0 ..< 3 {
                hidden = try residual("\(prefix).resnets.\(layer)",
                                      concatenated([hidden, skips.removeLast()], axis: -1),
                                      time: resnetTime, weights: weights)
                if level > 0 {
                    hidden = try spatialTransformer("\(prefix).attentions.\(layer)",
                                                    key: "up_\(level)_\(layer)_0", hidden,
                                                    weights: weights, transform: transform)
                }
            }
            if level < 3 {
                let batch = hidden.dim(0), height = hidden.dim(1), width = hidden.dim(2), channels = hidden.dim(3)
                let expanded = broadcast(hidden.reshaped(batch, height, 1, width, 1, channels),
                                         to: [batch, height, 2, width, 2, channels])
                hidden = try conv(prefix + ".upsample.conv", expanded.reshaped(batch, 2 * height, 2 * width, channels),
                                  weights: weights)
            }
            finishStage(hidden)
        }
        let normalized = try groupNorm("conv_norm_out", hidden, weights: weightsForStage("conv_norm_out"))
        return try conv("conv_out", silu(normalized), weights: weightsForStage("conv_out")).transposed(0, 3, 1, 2)
    }

    private func finishStage(_ value: MLXArray) {
        if materializeStages { eval(value) }
    }

    private func residual(_ name: String, _ input: MLXArray, time: MLXArray, weights: ModelWeights) throws -> MLXArray {
        let normalized = try groupNorm(name + ".norm1", input, weights: weights)
        let first = try conv(name + ".conv1", silu(normalized), weights: weights)
        let projected = try weights.linear(name + ".time_emb_proj", time)
        let projection = projected[0 ..< input.dim(0)].reshaped(input.dim(0), 1, 1, -1)
        let normalizedAfterTime = try groupNorm(name + ".norm2", first + projection, weights: weights)
        let second = try conv(name + ".conv2", silu(normalizedAfterTime), weights: weights)
        let shortcut = try input.dim(3) == second.dim(3) ? input
            : conv(name + ".conv_shortcut", input, weights: weights, padding: 0)
        return shortcut + second
    }

    private func spatialTransformer(
        _ name: String, key: String, _ input: MLXArray, weights: ModelWeights,
        transform: (String, ModelWeights, MLXArray) throws -> MLXArray
    ) throws -> MLXArray {
        let block = weights.scoped(to: name)
        let normalized = try groupNorm(name + ".norm", input, weights: weights)
            .reshaped(input.dim(0), input.dim(1) * input.dim(2), input.dim(3))
        let projected = try block.linear("proj_in", normalized)
        let result = try transform(key, block.scoped(to: "transformer_blocks.0"), projected)
        return try input + block.linear("proj_out", result).reshaped(input.shape)
    }

    private func groupNorm(_ name: String, _ input: MLXArray, weights: ModelWeights) throws -> MLXArray {
        let batch = input.dim(0)
        let groups = 32
        let groupWidth = input.dim(3) / groups
        let grouped = input.reshaped(batch, -1, groups, groupWidth).transposed(0, 2, 1, 3)
            .reshaped(batch, groups, -1)
        let normalized = MLXFast.layerNorm(grouped, eps: 1e-5)
            .reshaped(batch, groups, -1, groupWidth).transposed(0, 2, 1, 3).reshaped(input.shape)
        return try weights.tensor(name + ".weight") * normalized + weights.tensor(name + ".bias")
    }

    private func conv(_ name: String, _ input: MLXArray, weights: ModelWeights,
                      stride: Int = 1, padding: Int = 1) throws -> MLXArray {
        let kernel = try weights.tensor(name + ".weight")
        let bias = try weights.tensor(name + ".bias")
        // MLX's Metal Winograd path requires at least 4096 input pixels.
        // At 16x16, four extra independent rows keep a 12-row branch on
        // the same convolution path as the 36-row Quality batch.
        if alignSequentialQuality, stride == 1, input.dim(1) == 16, kernel.dim(1) == 3 {
            let padded = concatenated([input, input[0 ..< 4]], axis: 0)
            return conv2d(padded, kernel, padding: IntOrPair(padding))[0 ..< input.dim(0)] + bias
        }
        return conv2d(input, kernel, stride: IntOrPair(stride), padding: IntOrPair(padding)) + bias
    }
}
