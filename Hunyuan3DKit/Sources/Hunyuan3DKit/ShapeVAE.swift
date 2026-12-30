import Foundation
import MLX
import MLXNN

public struct ShapeVAE {
    private static let heads = 16
    private static let eps: Float = 1e-6
    private let weights: ModelWeights

    public init(safetensors source: URL) throws {
        weights = try ModelWeights(safetensors: source)
    }

    public func decode(_ latents: MLXArray) throws -> MLXArray {
        guard latents.ndim == 3, latents.dim(0) == 1, latents.dim(-1) == 64, latents.dtype == .float16 else {
            throw RuntimeError.invalidInput("Shape VAE expects FP16 [1,N,64] latents")
        }
        var x = try weights.linear("post_kl", latents * Float(1 / 1.0039506158752403))
        for index in 0..<16 {
            let layer = weights.scoped(to: "resblocks.\(index)")
            let normalized = try layer.norm("ln_1", x, eps: Self.eps)
            let joined = try layer.linear("c_qkv", normalized).reshaped(1, x.dim(1), Self.heads, 192)
            let q = try layer.norm("q_norm", joined[.ellipsis, ..<64], eps: Self.eps).transposed(0, 2, 1, 3)
            let k = try layer.norm("k_norm", joined[.ellipsis, 64..<128], eps: Self.eps).transposed(0, 2, 1, 3)
            let v = joined[.ellipsis, 128...].transposed(0, 2, 1, 3)
            x = try x + layer.linear("c_proj", attention(q, k, v))
            let ff = try layer.linear("mlp_fc", layer.norm("ln_2", x, eps: Self.eps))
            x = try x + layer.linear("mlp_proj", gelu(ff))
            eval(x)
        }
        return x
    }

    public func volumeDecoder(_ decoded: MLXArray) throws -> VolumeDecoder {
        try VolumeDecoder(weights: weights.retaining(prefixes: ["geo_decoder."]).scoped(to: "geo_decoder"),
                          decoded: decoded)
    }

    public struct VolumeDecoder {
        private let weights: ModelWeights
        private let keys: MLXArray
        private let values: MLXArray
        private let frequencies = MLXArray([Float(1), 2, 4, 8, 16, 32, 64, 128])

        fileprivate init(weights: ModelWeights, decoded: MLXArray) throws {
            self.weights = weights
            let normalized = try weights.norm("ln_2", decoded, eps: ShapeVAE.eps)
            let kv = try weights.linear("c_kv", normalized).reshaped(1, decoded.dim(1), ShapeVAE.heads, 128)
            keys = try weights.norm("k_norm", kv[.ellipsis, ..<64], eps: ShapeVAE.eps).transposed(0, 2, 1, 3)
            values = kv[.ellipsis, 64...].transposed(0, 2, 1, 3)
            eval(keys, values)
        }

        public func query(_ points: MLXArray) throws -> MLXArray {
            guard points.ndim == 3, points.dim(0) == 1, points.dim(-1) == 3 else {
                throw RuntimeError.invalidInput("Shape volume points must be [1,N,3]")
            }
            let half = points.asType(.float16)
            let angles = (half.asType(.float32).expandedDimensions(axis: -1) * frequencies)
                .reshaped(1, points.dim(1), 24)
            let features = concatenated([half.asType(.float32), sin(angles), cos(angles)], axis: -1).asType(.float16)
            var x = try weights.linear("query_proj", features)
            let q = try weights.linear("c_q", weights.norm("ln_1", x, eps: ShapeVAE.eps))
                .reshaped(1, points.dim(1), ShapeVAE.heads, 64)
            let normalized = try weights.norm("q_norm", q, eps: ShapeVAE.eps).transposed(0, 2, 1, 3)
            x = try x + weights.linear("c_proj", attention(normalized, keys, values))
            let ff = try weights.linear("mlp_fc", weights.norm("ln_3", x, eps: ShapeVAE.eps))
            x = try x + weights.linear("mlp_proj", gelu(ff))
            let logits = try weights.linear("output_proj", weights.norm("ln_post", x, eps: ShapeVAE.eps))
            eval(logits)
            return logits
        }
    }
}
