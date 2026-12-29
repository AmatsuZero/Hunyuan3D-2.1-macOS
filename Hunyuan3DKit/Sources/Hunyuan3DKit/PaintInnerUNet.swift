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

/// Paint denoiser with resident or stage-streamed FP16 weights.
package struct PaintInnerUNet {
    private let networkForPrediction: () throws -> PaintUNet

    package init(safetensors: URL, streamWeights: Bool) throws {
        if streamWeights {
            // Each prediction consumes the lazy arrays one stage at a time.
            networkForPrediction = {
                try PaintUNet(streaming: Self.loadWeights(safetensors), fusedDenseBias: true)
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

        let network = try networkForPrediction()
        return try network.forward(sample: sample, timestep: MLXArray([Float(timestep)]).asType(.float16)) {
            key, weights, hidden in
            let sequence = hidden.dim(1)
            let width = hidden.dim(2)
            let length = sequence * views
            guard let reference = conditions.references[key],
                  reference.shape == [branches, sequence, width], reference.dtype == .float16,
                  let rope = conditions.rotary[length], rope.cos.shape == [branches * 2, length, 64],
                  rope.sin.shape == rope.cos.shape, rope.cos.dtype == .float32, rope.sin.dtype == .float32 else {
                throw RuntimeError.invalidInput("Invalid Paint reference cache or RoPE for \(key)")
            }
            let output = try PaintTransformerBlock(weights: weights, heads: width / 64).forward(
                hidden, text: conditions.text, reference: reference, dino: conditions.dino,
                views: views, rotary: rope, referenceScales: conditions.referenceScales)
            if bounded {
                eval(output)
                try checkpoint(key)
            }
            return output
        }
    }

    package func predictSequential(sample: MLXArray, timestep: Int, conditions: PaintDenoisingCondition,
                                   bounded: Bool = false,
                                   blockCompleted: (Int, String) throws -> Void = { _, _ in },
                                   branchCompleted: (Int) throws -> Void = { _ in }) throws -> MLXArray {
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
        for index in 0 ..< branchCount {
            let rows = (index * rowsPerBranch) ..< ((index + 1) * rowsPerBranch)
            let result = try predict(sample: sample[rows], timestep: timestep, conditions: conditions.branch(index),
                                     bounded: bounded) { key in
                try blockCompleted(index, key)
            }
            eval(result)
            try branchCompleted(index)
            outputs.append(result)
        }
        return concatenated(outputs, axis: 0)
    }
}
