import Foundation
import Hunyuan3DKit
import MLX

public enum PaintReferenceFixture {
    public static func run(input: URL, weights: URL, conditions: URL, output: URL,
                           progress: (String) throws -> Void) throws {
        let destination = try PaintFixtureOutput(output)
        let latent = try ModelWeights(safetensors: input).tensor("latent")
        guard latent.shape == [13, 4, 64, 64], latent.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected thirteen FP16 Paint VAE latents")
        }
        let caches = try PaintReferenceUNet.streamCache(
            safetensors: weights, reference: latent[0 ..< 1], conditions: conditions, checkpoint: progress)
        try destination.publish(caches)
    }
}
