import Foundation
import Hunyuan3DKit
import MLX

public enum PaintDINOFixture {
    public static func run(input: URL, weights: URL, config: URL, conditions: URL, output: URL,
                           progress: (String) throws -> Void) throws {
        let manager = FileManager.default
        guard output.pathExtension == "safetensors", !manager.fileExists(atPath: output.path),
              (try? manager.destinationOfSymbolicLink(atPath: output.path)) == nil else {
            throw RuntimeError.invalidInput("Expected a new Paint DINO safetensors output")
        }
        let file = try FileHandle(forReadingFrom: input)
        defer { try? file.close() }
        let size = 512 * 512 * 3
        guard let rgb = try file.read(upToCount: size + 1), rgb.count == size else {
            throw RuntimeError.invalidInput("Expected a 512 × 512 Paint RGB8 reference")
        }
        let pixels = try PaintDINOCondition.pixelValues(referenceRGB: Array(rgb))
        eval(pixels)
        try progress("load_start")
        let encoder = try PaintDINOCondition(safetensors: weights, config: config, conditions: conditions)
        try progress("encode_start")
        let hidden = try encoder.encode(pixelValues: pixels)
        try progress("project_start")
        let projected = try encoder.projectCFG(hidden: hidden)
        try progress("project_end")
        let arrays = ["pixel_values": pixels, "hidden": hidden, "paint_dino": projected]
        let temporary = output.deletingLastPathComponent().appendingPathComponent("\(UUID()).safetensors")
        defer { try? manager.removeItem(at: temporary) }
        try save(arrays: arrays, url: temporary)
        try manager.linkItem(at: temporary, to: output)
    }
}
