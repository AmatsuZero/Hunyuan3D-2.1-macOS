import CoreGraphics
import Foundation
import MLX

/// Runs foreground image through Shape on the current Apple device.
public enum ShapeOnly {
    public static func generate(foreground: URL, conditioner: URL, dit: URL, vae: URL,
                                steps: Int, resolution: Int, seed: UInt64,
                                progress: ((String) throws -> Void)? = nil) throws -> ShapeSurface {
        try generate(dit: dit, vae: vae, steps: steps, resolution: resolution, seed: seed,
                     expertRows: .fixed, progress: progress) {
            try ShapeCondition(safetensors: conditioner).encode(foreground: foreground)
        }
    }

    package static func generate(foreground: CGImage, conditioner: URL, dit: URL, vae: URL,
                                 steps: Int, resolution: Int, seed: UInt64,
                                 expertRows: ShapeExpertRows, precision: ShapeBundle.DiT = .q8,
                                 progress: @escaping (String) throws -> Void) throws -> ShapeSurface {
        try generate(dit: dit, vae: vae, steps: steps, resolution: resolution, seed: seed,
                     expertRows: expertRows, precision: precision, progress: progress) {
            let pixels = try ShapeCondition.pixelValues(foreground: foreground)
            return try ShapeCondition(safetensors: conditioner).encode(pixelValues: pixels)
        }
    }

    private static func generate(dit: URL, vae: URL, steps: Int, resolution: Int, seed: UInt64,
                                 expertRows: ShapeExpertRows, precision: ShapeBundle.DiT = .q8,
                                 progress: ((String) throws -> Void)?,
                                 conditioning: () throws -> MLXArray) throws -> ShapeSurface {
        try progress?("conditioning_start")
        let condition = try conditioning()
        Memory.clearCache()
        try progress?("conditioning_done")
        let latent = try denoise(condition: condition, weights: dit, steps: steps, seed: seed,
                                 expertRows: expertRows, precision: precision, progress: progress)
        Memory.clearCache()
        try progress?("denoise_done")
        return try decode(latent: latent, weights: vae, resolution: resolution, progress: progress)
    }

    private static func denoise(condition: MLXArray, weights: URL, steps: Int, seed: UInt64,
                                expertRows: ShapeExpertRows, precision: ShapeBundle.DiT,
                                progress: ((String) throws -> Void)?) throws -> MLXArray {
        let initial = MLXRandom.normal([1, 4096, 64], type: Float16.self, key: MLXRandom.key(seed))
        let dit = try ShapeDiT(safetensors: weights, affineBits: precision.rawValue, expertRows: expertRows)
        return try dit.denoise(initial, condition: condition, steps: steps) { step, pass, block in
            try progress?("dit_\(step)_\(pass)_\(block)")
        }
    }

    public static func decode(latent: MLXArray, weights: URL, resolution: Int,
                              progress: ((String) throws -> Void)? = nil) throws -> ShapeSurface {
        try progress?("vae_start")
        let decoder = try makeVolumeDecoder(latent: latent, weights: weights)
        Memory.clearCache()
        try progress?("volume_start")
        return try ShapeSurface(decoder: decoder, resolution: resolution, willExtract: {
            try progress?("surface")
        }) {
            try progress?("volume_\($0)_\($1)")
        }
    }

    private static func makeVolumeDecoder(latent: MLXArray, weights: URL) throws -> ShapeVAE.VolumeDecoder {
        let vae = try ShapeVAE(safetensors: weights)
        return try vae.volumeDecoder(vae.decode(latent))
    }
}
