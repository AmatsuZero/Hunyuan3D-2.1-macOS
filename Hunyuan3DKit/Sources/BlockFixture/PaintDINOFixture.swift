import Foundation
import Hunyuan3DKit
import MLX

public enum PaintDINOFixture {
    public static func run(input: URL, weights: URL, config: URL, conditions: URL, output: URL,
                           progress: (String) throws -> Void) throws {
        try run(input: input, source: .dense(weights: weights, config: config),
                conditions: conditions, output: output, progress: progress)
    }

    package static func run(input: URL, source: PaintDINOCondition.Source, conditions: URL, output: URL,
                            progress: (String) throws -> Void) throws {
        let destination = try PaintFixtureOutput(output)
        let file = try FileHandle(forReadingFrom: input)
        defer { try? file.close() }
        let size = 512 * 512 * 3
        guard let rgb = try file.read(upToCount: size + 1), rgb.count == size else {
            throw RuntimeError.invalidInput("Expected a 512 × 512 Paint RGB8 reference")
        }
        let pixels = try PaintDINOCondition.pixelValues(referenceRGB: Array(rgb))
        eval(pixels)
        try progress("load_start")
        let encoder = try PaintDINOCondition(source: source, conditions: conditions)
        try progress("encode_start")
        let hidden = try encoder.encode(pixelValues: pixels)
        try progress("project_start")
        let projected = try encoder.projectCFG(hidden: hidden)
        try progress("project_end")
        try destination.publish(["pixel_values": pixels, "hidden": hidden, "paint_dino": projected])
    }
}
