import Foundation
import MLX

/// Frozen per-resolution and per-branch tensors for Paint denoising.
package struct PaintDenoisingCondition {
    let text: MLXArray
    let dino: MLXArray
    let references: [String: MLXArray]
    let rotary: [Int: (cos: MLXArray, sin: MLXArray)]
    let referenceScales: MLXArray
    let views: Int

    package init(text: MLXArray, dino: MLXArray, references: [String: MLXArray],
                 rotary: [Int: (cos: MLXArray, sin: MLXArray)], referenceScales: MLXArray, views: Int) {
        self.text = text
        self.dino = dino
        self.references = references
        self.rotary = rotary
        self.referenceScales = referenceScales
        self.views = views
    }

    func branch(_ index: Int) -> PaintDenoisingCondition {
        let span = 2 * views
        let rows = (index * span) ..< ((index + 1) * span)
        let ropeRows = (index * 2) ..< ((index + 1) * 2)
        let batch = index ..< (index + 1)
        return PaintDenoisingCondition(
            text: text[rows], dino: dino[batch], references: references.mapValues { $0[batch] },
            rotary: rotary.mapValues { ($0.cos[ropeRows], $0.sin[ropeRows]) },
            referenceScales: referenceScales[batch], views: views)
    }
}

/// Paint denoiser with resident or stage-streamed weights.
public struct PaintInnerUNet {
    public enum Source: Sendable {
        case dense(URL)
        case q8Bundle(URL)
    }

    private let networkForPrediction: () throws -> PaintUNet

    package init(streaming source: Source) throws {
        switch source {
        case let .dense(url):
            self = try PaintInnerUNet(safetensors: url, streamWeights: true)
        case let .q8Bundle(directory):
            // Validate once per generation. Each CFG branch reopens lazy arrays by stage.
            let url = try ModelBundle.paintInnerQ8(at: directory)
            networkForPrediction = {
                try PaintUNet(streaming: loadArrays(url: url), fusedDenseBias: true, affineBits: 8)
            }
        }
    }

    package init(safetensors: URL, streamWeights: Bool, weightAccess: ((String, Int) -> Void)? = nil,
                 stageCacheBytes: Int = 0, cacheAccess: ((Int, Bool) -> Void)? = nil,
                 canRetain: ((Int) -> Bool)? = nil) throws {
        guard stageCacheBytes >= 0, streamWeights || stageCacheBytes == 0 else {
            throw RuntimeError.invalidInput("Stage residency requires a nonnegative streaming budget")
        }
        if streamWeights {
            let cache = stageCacheBytes > 0
                ? PaintStageCache(byteLimit: stageCacheBytes, record: cacheAccess, canRetain: canRetain) : nil
            // All predictions in this replay use the same immutable weight file.
            networkForPrediction = {
                try PaintUNet(streaming: Self.loadWeights(safetensors), fusedDenseBias: true,
                              stageCache: cache, weightAccess: weightAccess)
            }
        } else {
            let tensors = try Self.loadWeights(safetensors)
            eval(Array(tensors.values))
            let network = PaintUNet(weights: ModelWeights(tensors: tensors, fusedDenseBias: true))
            networkForPrediction = { network }
        }
    }

    private static func loadWeights(_ safetensors: URL) throws -> [String: MLXArray] {
        let (tensors, metadata) = try loadArraysAndMetadata(url: safetensors)
        guard metadata["schema"] == "hy3d-inner-unet-mlx-v1",
              metadata["layout"] == "conv2d=OHWI;linear=OI;norm=channels",
              metadata["dtype"] == "float16", tensors.count == 1054,
              tensors.values.allSatisfy({ $0.dtype == .float16 }) else {
            throw RuntimeError.invalidInput("Expected FP16 Paint Inner UNet weights")
        }
        return tensors
    }

    package func predict(sample: MLXArray, timestep: Int, conditions: PaintDenoisingCondition,
                         bounded: Bool, checkpoint: (String) throws -> Void) throws -> MLXArray {
        try predict(samples: [sample], timestep: timestep, conditions: conditions, bounded: bounded,
                    firstBranch: nil) { _, key in try checkpoint(key) }[0]
    }

    private func validate(sample: MLXArray, conditions: PaintDenoisingCondition) throws {
        let views = conditions.views
        let branches = conditions.referenceScales.size
        guard views > 0, branches > 0, sample.ndim == 4, sample.dim(1) == 12,
              sample.dim(0) == branches * 2 * views, sample.dtype == .float16,
              sample.dim(2) >= 8, sample.dim(3) >= 8, sample.dim(2) % 8 == 0, sample.dim(3) % 8 == 0,
              conditions.text.shape == [sample.dim(0), 77, 1024], conditions.text.dtype == .float16,
              conditions.dino.ndim == 3, conditions.dino.dim(0) == branches, conditions.dino.dim(2) == 1024,
              conditions.dino.dtype == .float16, conditions.referenceScales.shape == [branches],
              conditions.referenceScales.dtype == .float16 else {
            throw RuntimeError.invalidInput("Unexpected Paint denoising inputs")
        }
    }

    private func predict(samples: [MLXArray], timestep: Int, conditions full: PaintDenoisingCondition,
                         bounded: Bool, firstBranch: Int?,
                         firstSpatialProjIn: MLXArray? = nil,
                         firstSelfAttentionQKV: (branch: Int, tensors: PaintSelfAttentionQKV)? = nil,
                         firstReferenceMultiviewDeltas: (branch: Int, tensors: PaintReferenceMultiviewDeltas)? = nil,
                         firstReferenceMultiviewBranch: Int? = nil,
                         checkpoint: (Int, String) throws -> Void,
                         diagnostic: ((Int, String, MLXArray) -> Void)? = nil) throws -> [MLXArray] {
        let branchConditions = try samples.enumerated().map { index, sample in
            let condition = firstBranch.map { full.branch($0 + index) } ?? full
            try validate(sample: sample, conditions: condition)
            return condition
        }
        let branchOffset = firstBranch ?? 0
        var network = try networkForPrediction()
        let alignQuality = firstBranch != nil && samples[0].shape == [12, 12, 64, 64]
        network.alignSequentialQuality = alignQuality
        return try network.forward(samples: samples, timestep: MLXArray([Float(timestep)]).asType(.float16),
                                   transform: { index, key, weights, hidden in
            let branch = branchOffset + index
            let conditions = branchConditions[index]
            let views = conditions.views
            // The 8x8 block's reference and feed-forward projections depend on
            // the GEMM row count. Replicate this branch only at the bottleneck.
            let expand = alignQuality && key == "mid_0_0"
            let inputs = expand ? full : conditions
            let batch = inputs.referenceScales.size
            let sequence = hidden.dim(1)
            let width = hidden.dim(2)
            let length = sequence * views
            guard let reference = inputs.references[key],
                  reference.shape == [batch, sequence, width], reference.dtype == .float16,
                  let rope = inputs.rotary[length], rope.cos.shape == [batch * 2, length, 64],
                  rope.sin.shape == rope.cos.shape, rope.cos.dtype == .float32, rope.sin.dtype == .float32 else {
                throw RuntimeError.invalidInput("Invalid Paint reference cache or RoPE for \(key)")
            }
            var features = expand ? concatenated([hidden, hidden, hidden], axis: 0) : hidden
            if key == "down_0_0_0", let donor = firstSpatialProjIn {
                guard donor.shape == features.shape, donor.dtype == features.dtype else {
                    throw RuntimeError.invalidInput("Invalid first spatial proj_in donor shape or dtype")
                }
                features = donor
                diagnostic?(branch, key + ".proj_in_consumed", features)
            }
            var output = try PaintTransformerBlock(weights: weights, heads: width / 64).forward(
                features, text: inputs.text, reference: reference, dino: inputs.dino,
                views: views, rotary: rope, referenceScales: inputs.referenceScales,
                substituteSelfAttentionQKV: key == "down_0_0_0" && firstSelfAttentionQKV?.branch == branch
                    ? firstSelfAttentionQKV?.tensors : nil,
                substituteReferenceMultiviewDeltas: key == "down_0_0_0" && firstReferenceMultiviewDeltas?.branch == branch
                    ? firstReferenceMultiviewDeltas?.tensors : nil,
                traceReferenceMultiview: key == "down_0_0_0" && firstReferenceMultiviewBranch == branch,
                diagnostic: diagnostic.map { callback in { label, value in callback(branch, key + "." + label, value) } })
            if expand {
                let start = branch * hidden.dim(0)
                output = output[start ..< start + hidden.dim(0)]
            }
            if bounded {
                eval(output)
                try checkpoint(branch, key)
            }
            return output
        }, diagnostic: diagnostic.map { callback in
            // The outer UNet reports indices relative to this group of branches.
            { index, label, value in callback(branchOffset + index, label, value) }
        })
    }

    package func predictSequential(sample: MLXArray, timestep: Int, conditions: PaintDenoisingCondition,
                                   bounded: Bool = false, reuseStages: Bool = false,
                                   firstSpatialProjIn: MLXArray? = nil,
                                   firstSelfAttentionQKV: (branch: Int, tensors: PaintSelfAttentionQKV)? = nil,
                                   firstReferenceMultiviewDeltas: (branch: Int, tensors: PaintReferenceMultiviewDeltas)? = nil,
                                   firstReferenceMultiviewBranch: Int? = nil,
                                   blockCompleted: (Int, String) throws -> Void = { _, _ in },
                                   branchCompleted: (Int) throws -> Void = { _ in },
                                   diagnostic: ((Int, String, MLXArray) -> Void)? = nil) throws -> MLXArray {
        let branchCount = conditions.referenceScales.size
        let rowsPerBranch = conditions.views * 2
        guard sample.ndim == 4, sample.dim(0) == branchCount * rowsPerBranch, branchCount == 3 else {
            throw RuntimeError.invalidInput("Sequential Paint CFG requires three branches")
        }
        guard conditions.text.ndim == 3, conditions.text.dim(0) == sample.dim(0),
              conditions.dino.ndim == 3, conditions.dino.dim(0) == branchCount,
              conditions.references.values.allSatisfy({ $0.ndim == 3 && $0.dim(0) == branchCount }),
              conditions.rotary.values.allSatisfy({
                  $0.cos.ndim == 3 && $0.cos.dim(0) == 2 * branchCount && $0.sin.shape == $0.cos.shape
              }) else {
            throw RuntimeError.invalidInput("Incomplete sequential Paint conditions")
        }
        var outputs: [MLXArray] = []
        let groupSize = reuseStages ? branchCount : 1
        for first in stride(from: 0, to: branchCount, by: groupSize) {
            let samples = (first ..< first + groupSize).map { branch in
                sample[(branch * rowsPerBranch) ..< ((branch + 1) * rowsPerBranch)]
            }
            let predictions = try predict(samples: samples, timestep: timestep, conditions: conditions,
                                          bounded: bounded, firstBranch: first, firstSpatialProjIn: firstSpatialProjIn,
                                          firstSelfAttentionQKV: firstSelfAttentionQKV,
                                          firstReferenceMultiviewDeltas: firstReferenceMultiviewDeltas,
                                          firstReferenceMultiviewBranch: firstReferenceMultiviewBranch,
                                          checkpoint: blockCompleted,
                                          diagnostic: diagnostic)
            for (index, result) in predictions.enumerated() {
                eval(result)
                try branchCompleted(first + index)
                outputs.append(result)
            }
        }
        return concatenated(outputs, axis: 0)
    }
}
