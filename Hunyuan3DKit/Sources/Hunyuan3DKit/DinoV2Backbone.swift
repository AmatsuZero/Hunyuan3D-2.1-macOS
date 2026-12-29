import Foundation
import MLX

/// The two DINOv2 backbones use the same patch, attention and residual path.
struct DinoV2Backbone {
    enum Variant {
        case shapeLarge
        case paintGiant
    }

    private let weights: ModelWeights
    private let variant: Variant
    private let imageSize: Int
    private let hiddenSize: Int
    private let layerCount: Int
    private let headCount: Int

    init(weights: ModelWeights, variant: Variant) {
        self.weights = weights
        self.variant = variant
        switch variant {
        case .shapeLarge:
            (imageSize, hiddenSize, layerCount, headCount) = (518, 1024, 24, 16)
        case .paintGiant:
            (imageSize, hiddenSize, layerCount, headCount) = (224, 1536, 40, 24)
        }
    }

    func encode(_ pixelValues: MLXArray) throws -> MLXArray {
        guard pixelValues.ndim == 4, pixelValues.dim(0) > 0,
              Array(pixelValues.shape.dropFirst()) == [3, imageSize, imageSize] else {
            throw RuntimeError.invalidInput("DINOv2 expects NCHW pixels at \(imageSize) × \(imageSize)")
        }
        let batch = pixelValues.dim(0)
        let embedding = weights.scoped(to: "embeddings")
        let prefix = "patch_embeddings.projection"
        let patchWeights = try embedding.tensor(prefix + ".weight").transposed(0, 2, 3, 1)
        let patchBias = try embedding.tensor(prefix + ".bias")
        let pixels = pixelValues.asType(.float16).transposed(0, 2, 3, 1)
        let patches = conv2d(pixels, patchWeights, stride: 14) + patchBias
        let cls = try embedding.tensor("cls_token")
        let clsTokens = batch == 1 ? cls : broadcast(cls, to: [batch, 1, hiddenSize])
        let tokens = concatenated([clsTokens, patches.reshaped(batch, -1, hiddenSize)], axis: 1)
        let positions = try embedding.tensor("position_embeddings")
        var hidden = try tokens + positionEmbedding(positions)

        for index in 0..<layerCount {
            let layer = weights.scoped(to: "encoder.layer.\(index)")
            let normalized = try layer.norm("norm1", hidden, eps: 1e-6)
            let projections = layer.scoped(to: "attention.attention")
            let q = try headLayout(projections.linear("query", normalized), heads: headCount)
            let k = try headLayout(projections.linear("key", normalized), heads: headCount)
            let v = try headLayout(projections.linear("value", normalized), heads: headCount)
            let attended = try layer.linear("attention.output.dense", attention(q, k, v))
            hidden = try hidden + attended * layer.tensor("layer_scale1.lambda1")

            let ffInput = try layer.norm("norm2", hidden, eps: 1e-6)
            let ffOutput: MLXArray
            switch variant {
            case .shapeLarge:
                let ff = try layer.linear("mlp.fc1", ffInput)
                let activation = ff * Float(0.5) * (Float(1) + erf(ff * Float(1 / sqrt(2.0))))
                ffOutput = try layer.linear("mlp.fc2", activation)
            case .paintGiant:
                let ff = try layer.linear("mlp.weights_in", ffInput)
                let midpoint = ff.dim(-1) / 2
                let gate = ff[.ellipsis, ..<midpoint]
                let value = ff[.ellipsis, midpoint...]
                ffOutput = try layer.linear("mlp.weights_out", (gate * sigmoid(gate)) * value)
            }
            hidden = try hidden + ffOutput * layer.tensor("layer_scale2.lambda1")
            eval(hidden)
        }
        let result = try weights.norm("layernorm", hidden, eps: 1e-6)
        eval(result)
        return result
    }

    private func positionEmbedding(_ positions: MLXArray) throws -> MLXArray {
        switch variant {
        case .shapeLarge:
            return positions.asType(.float16)
        case .paintGiant:
            // The stored 37×37 patch positions are interpolated to 16×16.
            // The CLS position is carried over independently of the patch grid.
            let sourceSize = 37, targetSize = imageSize / 14
            guard positions.shape == [1, 1 + sourceSize * sourceSize, hiddenSize] else {
                throw RuntimeError.invalidInput("Invalid Paint DINOv2 position grid")
            }
            // Match Python's FP32 host interpolation before the single FP16 cast.
            // Reduced-precision Metal matmul here can perturb the downstream patch tokens.
            let full = positions.asType(.float32, stream: .cpu)
            let grid = full[0, 1...].reshaped(sourceSize, sourceSize, hiddenSize)
            let resize = Self.bicubicMatrix(sourceSize: sourceSize, targetSize: targetSize)
            let rows = matmul(resize, grid.reshaped(sourceSize, -1), stream: .cpu)
                .reshaped(targetSize, sourceSize, hiddenSize)
            let transposedRows = rows.transposed(1, 0, 2).reshaped(sourceSize, -1)
            let resized = matmul(resize, transposedRows, stream: .cpu)
                .reshaped(targetSize, targetSize, hiddenSize).transposed(1, 0, 2)
            return concatenated([full[0..<1, 0..<1],
                                 resized.reshaped(1, -1, hiddenSize)], axis: 1).asType(.float16)
        }
    }

    private static func bicubicMatrix(sourceSize: Int, targetSize: Int) -> MLXArray {
        var matrix = [Float](repeating: 0, count: sourceSize * targetSize)
        let scale = Double(sourceSize) / Double(targetSize)
        for destination in 0..<targetSize {
            let center = (Double(destination) + 0.5) * scale - 0.5
            let base = Int(floor(center))
            let offsets = (base - 1)...(base + 2)
            let coefficients = offsets.map { cubicWeight(abs(center - Double($0))) }
            let total = coefficients.reduce(0, +)
            for (offset, coefficient) in zip(offsets, coefficients) {
                let source = min(max(offset, 0), sourceSize - 1)
                matrix[destination * sourceSize + source] += Float(coefficient / total)
            }
        }
        return MLXArray(matrix, [targetSize, sourceSize])
    }

    private static func cubicWeight(_ x: Double) -> Double {
        let a = -0.75
        if x <= 1 {
            return ((a + 2) * x - (a + 3)) * x * x + 1
        }
        if x < 2 {
            return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
        }
        return 0
    }
}
