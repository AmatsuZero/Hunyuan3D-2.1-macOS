import Foundation
import Hunyuan3DKit
import MLX

public enum PaintVAEFixture {
    public static func encode(input: URL, weights: URL, config: URL, output: URL,
                              progress: (String) throws -> Void) throws {
        let destination = try PaintFixtureOutput(output)
        let pixels = try ModelWeights(safetensors: input).tensor("rgb")
        guard pixels.shape == [13, 512, 512, 3], pixels.dtype == .uint8 else {
            throw RuntimeError.invalidInput("Expected one RGB8 reference, six normals and six positions")
        }
        try progress("load_start")
        let encoder = try PaintVAEEncoder(safetensors: weights, config: config)
        try progress("encode_start")
        let latent = try encoder.encode(rgb: pixels)
        eval(latent)
        try progress("encode_end")
        try destination.publish(["latent": latent])
    }

    public static func decode(input: URL, weights: URL, config: URL, output: URL,
                              progress: (String) throws -> Void) throws {
        let destination = try PaintFixtureOutput(output)
        let latent = try ModelWeights(safetensors: input).tensor("latent")
        guard latent.shape == [12, 4, 64, 64], latent.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected six albedo and six material FP16 latents")
        }
        try progress("load_start")
        let decoder = try PaintVAEDecoder(safetensors: weights, config: config)
        try progress("decode_start")
        let decoded = try decoder.decode(latents: latent)
        eval(decoded)
        try progress("decode_end")
        let rgb = PaintVAEDecoder.rgb8(decoded)
        eval(rgb)
        try progress("rgb8_end")
        try destination.publish(["decoded": decoded, "rgb": rgb])
    }
}
