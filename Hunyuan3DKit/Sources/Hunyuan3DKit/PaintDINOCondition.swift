import Foundation
import MLX

/// Paint DINOv2-Giant and its CFG projector. Inputs use Paint's 224px normalized NCHW contract.
public struct PaintDINOCondition {
    public enum Source: Sendable {
        case dense(weights: URL, config: URL)
        case q8Bundle(URL)
    }

    private struct Config: Decodable {
        let model_type: String
        let hidden_size: Int
        let num_hidden_layers: Int
        let num_attention_heads: Int
        let num_channels: Int
        let image_size: Int
        let patch_size: Int
        let layer_norm_eps: Float
        let qkv_bias: Bool
        let use_swiglu_ffn: Bool
    }

    private static let positionKey = "embeddings.position_embeddings"
    private let backbone: DinoV2Backbone
    private let projector: ModelWeights

    public init(safetensors: URL, config: URL, conditions: URL) throws {
        try self.init(source: .dense(weights: safetensors, config: config), conditions: conditions)
    }

    package init(source: Source, conditions: URL) throws {
        let files: (weights: URL, config: URL)
        switch source {
        case let .dense(weights, config):
            files = (weights, config)
        case let .q8Bundle(directory):
            files = try ModelBundle.paintDINOQ8(at: directory)
        }
        let model = try JSONDecoder().decode(Config.self, from: Data(contentsOf: files.config))
        guard model.model_type == "dinov2", model.hidden_size == 1536, model.num_hidden_layers == 40,
              model.num_attention_heads == 24, model.num_channels == 3, model.image_size == 518,
              model.patch_size == 14, model.layer_norm_eps == 1e-6, model.qkv_bias,
              model.use_swiglu_ffn else {
            throw RuntimeError.invalidInput("Unsupported Paint DINOv2-Giant configuration")
        }
        // Python uses nn.Linear for this projector, but explicit matmul + bias in the backbone.
        let projector = try ModelWeights(tensors: loadArrays(url: conditions), fusedDenseBias: true)
            .retaining(prefixes: ["image_proj_model_dino."]).scoped(to: "image_proj_model_dino")
        let projectorShapes = [
            "proj.weight": [4096, 1536], "proj.bias": [4096],
            "norm.weight": [1024], "norm.bias": [1024],
        ]
        let projectorWeights = try projectorShapes.map { name, shape in
            let value = try projector.tensor(name)
            guard value.shape == shape, value.dtype == .float16 else {
                throw RuntimeError.invalidInput("Invalid Paint DINO projector tensor \(name)")
            }
            return value
        }
        eval(projectorWeights)
        self.projector = projector
        let weights: ModelWeights
        switch source {
        case .dense:
            weights = try Self.loadBackboneWeights(files.weights)
        case .q8Bundle:
            // The bundle reader validated the packed layout and the FP32 position grid.
            weights = try ModelWeights(safetensors: files.weights, affineBits: 8)
        }
        backbone = DinoV2Backbone(weights: weights, variant: .paintGiant)
    }

    /// One uncompressed 512 × 512 RGB8 Paint reference in row-major order.
    public static func pixelValues(referenceRGB rgb: [UInt8]) throws -> MLXArray {
        let resized = try PaintConditionPixels.resizeRGB(rgb, width: 512, height: 512, outputSize: 256)
        let crop = MLXArray(resized, [256, 256, 3])[16..<240, 16..<240]
        let mean = MLXArray([Float(0.485), 0.456, 0.406])
        let deviation = MLXArray([Float(0.229), 0.224, 0.225])
        let normalized = (crop.asType(.float32) * Float(1.0 / 255.0) - mean) / deviation
        return normalized.transposed(2, 0, 1).reshaped(1, 3, 224, 224)
    }

    /// Each reference contributes 257 tokens, including its CLS token.
    public func encode(pixelValues: MLXArray) throws -> MLXArray {
        try backbone.encode(pixelValues).reshaped(1, -1, 1536)
    }

    /// Apply the learned projection to all three branches, including the two zero-token inputs.
    public func projectCFG(hidden: MLXArray) throws -> MLXArray {
        guard hidden.ndim == 3, hidden.dim(0) == 1, hidden.dim(1) > 0,
              hidden.dim(1).isMultiple(of: 257), hidden.dim(2) == 1536, hidden.dtype == .float16 else {
            throw RuntimeError.invalidInput("Invalid Paint DINO conditioning tokens")
        }
        let zero = zeros(like: hidden)
        let cfg = concatenated([zero, zero, hidden], axis: 0).reshaped(-1, 1536)
        let projected = try projector.linear("proj", cfg).reshaped(-1, 4, 1024)
        let result = try projector.norm("norm", projected, eps: 1e-5).reshaped(3, -1, 1024)
        eval(result)
        return result
    }

    private static func loadBackboneWeights(_ url: URL) throws -> ModelWeights {
        var tensors = try loadArrays(url: url)
        tensors.removeValue(forKey: "embeddings.mask_token")
        try validateWeights(tensors)
        let names = tensors.keys.sorted()
        // Convert bounded groups so load-time temporaries from the FP32 asset can be released.
        let groupSize = 16
        for start in stride(from: 0, to: names.count, by: groupSize) {
            let group = try names[start..<min(start + groupSize, names.count)].map { name in
                guard let value = tensors[name] else { throw RuntimeError.missingTensor(name) }
                let prepared = value.asType(name == positionKey ? .float32 : .float16)
                tensors[name] = prepared
                return prepared
            }
            eval(group)
        }
        return ModelWeights(tensors: tensors)
    }

    // Check the full layout before scheduling Metal operations on a user-supplied checkpoint.
    private static func validateWeights(_ tensors: [String: MLXArray]) throws {
        var expected = [
            "embeddings.cls_token": [1, 1, 1536], positionKey: [1, 1370, 1536],
            "embeddings.patch_embeddings.projection.weight": [1536, 3, 14, 14],
            "embeddings.patch_embeddings.projection.bias": [1536],
            "layernorm.weight": [1536], "layernorm.bias": [1536],
        ]
        for index in 0..<40 {
            let prefix = "encoder.layer.\(index)."
            for layer in 1...2 {
                expected[prefix + "norm\(layer).weight"] = [1536]
                expected[prefix + "norm\(layer).bias"] = [1536]
                expected[prefix + "layer_scale\(layer).lambda1"] = [1536]
            }
            for name in ["attention.key", "attention.query", "attention.value", "output.dense"] {
                expected[prefix + "attention.\(name).weight"] = [1536, 1536]
                expected[prefix + "attention.\(name).bias"] = [1536]
            }
            expected[prefix + "mlp.weights_in.weight"] = [8192, 1536]
            expected[prefix + "mlp.weights_in.bias"] = [8192]
            expected[prefix + "mlp.weights_out.weight"] = [1536, 4096]
            expected[prefix + "mlp.weights_out.bias"] = [1536]
        }
        guard tensors.count == expected.count else {
            throw RuntimeError.invalidInput("Unexpected Paint DINOv2-Giant checkpoint size")
        }
        for (name, shape) in expected {
            guard let tensor = tensors[name], tensor.shape == shape,
                  tensor.dtype == .float32 || tensor.dtype == .float16 else {
                throw RuntimeError.invalidInput("Invalid Paint DINOv2 tensor \(name)")
            }
        }
    }
}
