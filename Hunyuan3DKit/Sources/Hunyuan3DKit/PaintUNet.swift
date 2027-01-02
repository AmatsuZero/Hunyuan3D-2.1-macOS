import Foundation
import MLX
import MLXNN

/// One dense Inner UNet replay owns one cache. Its largest up block is the
/// only candidate, so a smaller budget falls back to pure streaming.
final class PaintStageCache {
    private let byteLimit: Int
    private let record: ((Int, Bool) -> Void)?
    private let canRetain: ((Int) -> Bool)?
    private var streamingOnly = false
    private var retained: [String: MLXArray]?

    init(byteLimit: Int, record: ((Int, Bool) -> Void)?, canRetain: ((Int) -> Bool)?) {
        self.byteLimit = byteLimit
        self.record = record
        self.canRetain = canRetain
    }

    func resolve(_ stage: String, tensors: [String: MLXArray]) -> [String: MLXArray] {
        guard !streamingOnly else { return tensors }
        let candidate = stage == "up_block_1"
        let bytes = candidate ? tensors.values.reduce(0) { $0 + $1.nbytes } : 0
        // Resident tensors already count against the live device budget. Once
        // revoked, stream for the rest of this replay to avoid cache churn.
        if let canRetain, !canRetain(retained == nil ? bytes : 0) {
            streamingOnly = true
            retained = nil
            record?(0, false)
            return tensors
        }
        guard bytes > 0, bytes <= byteLimit else { return tensors }
        if let retained {
            record?(bytes, true)
            return retained
        }
        retained = tensors
        record?(bytes, false)
        return tensors
    }
}

/// Common down, middle and up topology of the Paint reference and denoising networks.
struct PaintUNet {
    private let weightsForStage: (String) -> ModelWeights
    private let materializeStages: Bool
    private let transformerNormEps: Float
    var alignSequentialQuality = false

    init(weights: ModelWeights, transformerNormEps: Float = 1e-5) {
        weightsForStage = { _ in weights }
        materializeStages = false
        self.transformerNormEps = transformerNormEps
    }

    init(streaming tensors: [String: MLXArray], fusedDenseBias: Bool, affineBits: Int? = nil,
         stageCache: PaintStageCache? = nil, transformerNormEps: Float = 1e-5,
         weightAccess: ((String, Int) -> Void)? = nil) throws {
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
            let incoming = stageWeights.removeValue(forKey: stage) ?? [:]
            let tensors = stageCache?.resolve(stage, tensors: incoming) ?? incoming
            weightAccess?(stage, tensors.values.reduce(0) { $0 + $1.nbytes })
            return ModelWeights(tensors: tensors, affineBits: affineBits, fusedDenseBias: fusedDenseBias)
        }
        materializeStages = true
        self.transformerNormEps = transformerNormEps
    }

    func forward(
        sample: MLXArray, timestep: MLXArray,
        transform: (String, ModelWeights, MLXArray) throws -> MLXArray,
        diagnostic: ((Int, String, MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        try forward(samples: [sample], timestep: timestep) { _, key, weights, hidden in
            try transform(key, weights, hidden)
        }[0]
    }

    private struct Branch {
        var hidden: MLXArray
        var skips: [MLXArray] = []
    }

    // Every branch keeps its own skip connections. Only weights and the scalar
    // time projection are shared, so image operations retain their batch shapes.
    func forward(
        samples: [MLXArray], timestep: MLXArray,
        transform: (Int, String, ModelWeights, MLXArray) throws -> MLXArray,
        diagnostic: ((Int, String, MLXArray) -> Void)? = nil
    ) throws -> [MLXArray] {
        guard let sample = samples.first else {
            throw RuntimeError.invalidInput("Expected at least one Paint UNet input")
        }
        // The scalar timestep is shared by all CFG branches. Preserve the batched
        // FP16 matrix dimensions while evaluating image features one branch at a time.
        let rows = alignSequentialQuality ? 3 * sample.dim(0) : sample.dim(0)
        let frequencies = exp(-Float(Foundation.log(10_000.0)) * arange(160, dtype: .float32) / Float(160))
        let angles = broadcast(timestep.reshaped(-1), to: [rows]).asType(.float32)
            .expandedDimensions(axis: 1) * frequencies
        let embedding = concatenated([cos(angles), sin(angles)], axis: -1).asType(sample.dtype)
        let time = weightsForStage("time_embedding").scoped(to: "time_embedding")
        diagnostic?(0, "time_embedding.embedding", embedding[0 ..< sample.dim(0)])
        let firstTime = try time.linear("linear_1", embedding)
        diagnostic?(0, "time_embedding.linear_1", firstTime[0 ..< sample.dim(0)])
        let timeHidden = silu(firstTime)
        diagnostic?(0, "time_embedding.input", timeHidden[0 ..< sample.dim(0)])
        let temb = try time.linear("linear_2", timeHidden)
        diagnostic?(0, "time_embedding.linear_2", temb[0 ..< sample.dim(0)])
        let resnetTime = silu(temb)
        finishStage(resnetTime)

        var branches = samples.map { Branch(hidden: $0) }
        func stage(_ name: String, _ run: (Int, inout Branch, ModelWeights) throws -> Void) throws {
            let weights = weightsForStage(name)
            for index in branches.indices {
                try run(index, &branches[index], weights)
                finishStage(branches[index].hidden)
            }
        }

        try stage("conv_in") { index, branch, weights in
            branch.hidden = try conv("conv_in", branch.hidden.transposed(0, 2, 3, 1), weights: weights)
            diagnostic?(index, "conv_in", branch.hidden)
            branch.skips.append(branch.hidden)
        }
        for level in 0 ..< 4 {
            let prefix = "down_block_\(level)"
            try stage(prefix) { index, branch, weights in
                for layer in 0 ..< 2 {
                    let residualDiagnostic: ((String, MLXArray) -> Void)? =
                        level == 0 && layer == 0 ? diagnostic.map { callback in
                            { label, value in callback(index, "down_0_resnet_0.\(label)", value) }
                        } : nil
                    branch.hidden = try residual("\(prefix).resnets.\(layer)", branch.hidden,
                                                 time: resnetTime, weights: weights, diagnostic: residualDiagnostic)
                    if level < 3 {
                        branch.hidden = try spatialTransformer("\(prefix).attentions.\(layer)",
                                                               key: "down_\(level)_\(layer)_0", branch.hidden, weights: weights,
                                                               transform: { try transform(index, $0, $1, $2) },
                                                               diagnostic: diagnostic.map { callback in { label, value in callback(index, "down_\(level)_\(layer)_0.\(label)", value) } })
                    }
                    branch.skips.append(branch.hidden)
                }
                if level < 3 {
                    branch.hidden = try conv(prefix + ".downsample.conv", branch.hidden, weights: weights, stride: 2)
                    branch.skips.append(branch.hidden)
                }
            }
        }

        try stage("mid_resnet_0") { _, branch, weights in
            branch.hidden = try residual("mid_resnet_0", branch.hidden, time: resnetTime, weights: weights)
        }
        try stage("mid_attn") { index, branch, weights in
            branch.hidden = try spatialTransformer("mid_attn", key: "mid_0_0", branch.hidden, weights: weights,
                                                   transform: { try transform(index, $0, $1, $2) },
                                                   diagnostic: diagnostic.map { callback in { label, value in callback(index, "mid_0_0.\(label)", value) } })
        }
        try stage("mid_resnet_1") { _, branch, weights in
            branch.hidden = try residual("mid_resnet_1", branch.hidden, time: resnetTime, weights: weights)
        }

        for level in 0 ..< 4 {
            let prefix = "up_block_\(level)"
            try stage(prefix) { index, branch, weights in
                for layer in 0 ..< 3 {
                    branch.hidden = try residual("\(prefix).resnets.\(layer)",
                                                 concatenated([branch.hidden, branch.skips.removeLast()], axis: -1),
                                                 time: resnetTime, weights: weights)
                    if level > 0 {
                        branch.hidden = try spatialTransformer("\(prefix).attentions.\(layer)",
                                                               key: "up_\(level)_\(layer)_0", branch.hidden, weights: weights,
                                                               transform: { try transform(index, $0, $1, $2) },
                                                               diagnostic: diagnostic.map { callback in { label, value in callback(index, "up_\(level)_\(layer)_0.\(label)", value) } })
                    }
                }
                if level < 3 {
                    let hidden = branch.hidden
                    let batch = hidden.dim(0), height = hidden.dim(1), width = hidden.dim(2), channels = hidden.dim(3)
                    let expanded = broadcast(hidden.reshaped(batch, height, 1, width, 1, channels),
                                             to: [batch, height, 2, width, 2, channels])
                    branch.hidden = try conv(prefix + ".upsample.conv",
                                             expanded.reshaped(batch, 2 * height, 2 * width, channels), weights: weights)
                }
            }
        }
        let norm = weightsForStage("conv_norm_out")
        let output = weightsForStage("conv_out")
        return try branches.map { branch in
            let normalized = try groupNorm("conv_norm_out", branch.hidden, weights: norm)
            return try conv("conv_out", silu(normalized), weights: output).transposed(0, 3, 1, 2)
        }
    }

    private func finishStage(_ value: MLXArray) {
        if materializeStages { eval(value) }
    }

    private func residual(_ name: String, _ input: MLXArray, time: MLXArray, weights: ModelWeights,
                          diagnostic: ((String, MLXArray) -> Void)? = nil) throws -> MLXArray {
        let normalized = try groupNorm(name + ".norm1", input, weights: weights)
        diagnostic?("norm1", normalized)
        let activated = silu(normalized)
        diagnostic?("silu1", activated)
        let first = try conv(name + ".conv1", activated, weights: weights,
                             preBiasDiagnostic: diagnostic.map { callback in { callback("conv1_pre_bias", $0) } })
        diagnostic?("conv1", first)
        let projected = try weights.linear(name + ".time_emb_proj", time)
        diagnostic?("time_emb_proj", projected[0 ..< input.dim(0)])
        let projection = projected[0 ..< input.dim(0)].reshaped(input.dim(0), 1, 1, -1)
        let normalizedAfterTime = try groupNorm(name + ".norm2", first + projection, weights: weights)
        diagnostic?("norm2", normalizedAfterTime)
        let second = try conv(name + ".conv2", silu(normalizedAfterTime), weights: weights)
        diagnostic?("conv2", second)
        let shortcut = try input.dim(3) == second.dim(3) ? input
            : conv(name + ".conv_shortcut", input, weights: weights, padding: 0)
        let output = shortcut + second
        diagnostic?("output", output)
        return output
    }

    private func spatialTransformer(
        _ name: String, key: String, _ input: MLXArray, weights: ModelWeights,
        transform: (String, ModelWeights, MLXArray) throws -> MLXArray,
        diagnostic: ((String, MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        let block = weights.scoped(to: name)
        let normalized = try groupNorm(name + ".norm", input, weights: weights, eps: transformerNormEps)
            .reshaped(input.dim(0), input.dim(1) * input.dim(2), input.dim(3))
        diagnostic?("norm", normalized)
        let projected = try block.linear("proj_in", normalized)
        diagnostic?("proj_in", projected)
        let result = try transform(key, block.scoped(to: "transformer_blocks.0"), projected)
        if key == "down_0_0_0" {
            diagnostic?("transformer_out", result)
        }
        let projectedOut = try block.linear("proj_out", result).reshaped(input.shape)
        diagnostic?("proj_out", projectedOut)
        let output = input + projectedOut
        diagnostic?("residual", output)
        return output
    }

    private func groupNorm(_ name: String, _ input: MLXArray, weights: ModelWeights,
                           eps: Float = 1e-5) throws -> MLXArray {
        let batch = input.dim(0)
        let groups = 32
        let groupWidth = input.dim(3) / groups
        let grouped = input.reshaped(batch, -1, groups, groupWidth).transposed(0, 2, 1, 3)
            .reshaped(batch, groups, -1)
        let normalized = MLXFast.layerNorm(grouped, eps: eps)
            .reshaped(batch, groups, -1, groupWidth).transposed(0, 2, 1, 3).reshaped(input.shape)
        return try weights.tensor(name + ".weight") * normalized + weights.tensor(name + ".bias")
    }

    private func conv(_ name: String, _ input: MLXArray, weights: ModelWeights,
                      stride: Int = 1, padding: Int = 1,
                      preBiasDiagnostic: ((MLXArray) -> Void)? = nil) throws -> MLXArray {
        let kernel = try weights.tensor(name + ".weight")
        let bias = try weights.tensor(name + ".bias")
        // MLX's Metal Winograd path requires at least 4096 input pixels.
        // At 16x16, four extra independent rows keep a 12-row branch on
        // the same convolution path as the 36-row Quality batch.
        if alignSequentialQuality, stride == 1, input.dim(1) == 16, kernel.dim(1) == 3 {
            let padded = concatenated([input, input[0 ..< 4]], axis: 0)
            let raw = conv2d(padded, kernel, padding: IntOrPair(padding))[0 ..< input.dim(0)]
            preBiasDiagnostic?(raw)
            return raw + bias
        }
        let raw = conv2d(input, kernel, stride: IntOrPair(stride), padding: IntOrPair(padding))
        preBiasDiagnostic?(raw)
        return raw + bias
    }
}
