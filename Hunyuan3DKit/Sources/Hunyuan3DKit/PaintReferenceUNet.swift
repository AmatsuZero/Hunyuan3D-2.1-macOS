import Foundation
import MLX

/// Lean Paint reference forward with FP16 attention caches.
package enum PaintReferenceUNet {
    private static func loadStreamingNetwork(_ safetensors: URL) throws -> (PaintUNet, DType) {
        let (tensors, metadata) = try loadArraysAndMetadata(url: safetensors)
        let legacySchema = "hy3d-reference-unet-mlx-v1"
        let computeType: DType
        if metadata["schema"] == legacySchema && metadata["dtype"] == "float32",
           metadata["parameter_count"] == String(tensors.count) {
            computeType = .float32
        } else if metadata["schema"] == "hunyuan3d.mobile.weights.v2",
                  metadata["source_schema"] == legacySchema,
                  metadata["component"] == "paint-reference-lean-fp16" {
            computeType = .float16
        } else {
            throw RuntimeError.invalidInput("Unsupported Paint Reference UNet weight format")
        }
        guard metadata["layout"] == "conv2d=OHWI;linear=OI;norm=channels", tensors.count == 686,
              tensors.values.allSatisfy({ $0.dtype == computeType }) else {
            throw RuntimeError.invalidInput("Invalid lean Paint Reference UNet tensor layout or precision")
        }
        return (try PaintUNet(streaming: tensors, fusedDenseBias: true), computeType)
    }

    package static func streamCache(
        safetensors: URL, reference: MLXArray, conditions: URL, requireFP32: Bool = false,
        checkpoint: (String) throws -> Void
    ) throws -> [String: MLXArray] {
        guard reference.shape == [1, 4, 64, 64], reference.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected one FP16 Paint reference latent")
        }
        try checkpoint("reference_load_start")
        let value = try ModelWeights(safetensors: conditions).tensor("learned_text_clip_ref")
        guard value.shape == [77, 1024], value.dtype == .float16 else {
            throw RuntimeError.invalidInput("Unexpected Paint reference text conditioning")
        }
        let text = broadcast(value, to: [3, 77, 1024])
        eval(text)
        let (network, computeType) = try loadStreamingNetwork(safetensors)
        guard !requireFP32 || computeType == .float32 else {
            throw RuntimeError.invalidInput("Paint Quality requires FP32 reference weights")
        }
        try checkpoint("reference_start")
        // Preserve the batched projection dimensions used by all three CFG branches.
        let rows = repeated(reference, count: 3, axis: 0).asType(computeType)
        let timestep = MLXArray([Float(0)])
        let referenceGelu = computeType == .float32 ? try ReferenceGelu() : nil
        var caches: [String: MLXArray] = [:]
        let encoder = text.asType(computeType)
        let output = try network.forward(sample: rows, timestep: timestep) { key, weights, hidden in
            let block = PaintTransformerBlock(weights: weights, heads: hidden.dim(-1) / 64)
            let (next, normalized) = try block.writeReference(hidden, text: encoder, referenceGelu: referenceGelu)
            let cache = normalized.asType(.float16)
            eval(next, cache)
            try checkpoint("reference_\(key)_end")
            caches[key] = cache
            return next
        }
        eval([output] + Array(caches.values))
        guard caches.count == 16 else {
            throw RuntimeError.invalidInput("Expected sixteen Paint reference cache entries")
        }
        if let referenceGelu {
            guard referenceGelu.calls == 16 else {
                throw RuntimeError.invalidInput("Expected sixteen FP32 reference GELU dispatches")
            }
            try checkpoint("reference_gelu_16_end")
        }
        try checkpoint("reference_end")
        return caches
    }
}
