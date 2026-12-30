import Foundation
import Hunyuan3DKit
import Metal
import MLX

public enum PaintGeometryFixture {
    private struct Size: Decodable {
        let width: Int
        let height: Int
    }

    static func reference(input: URL) throws -> [UInt8] {
        let size = try JSONDecoder().decode(Size.self,
            from: Data(contentsOf: input.appendingPathComponent("foreground-size.json")))
        guard (1...4096).contains(size.width), (1...4096).contains(size.height) else {
            throw RuntimeError.invalidInput("Invalid Paint foreground size")
        }
        let pixels = try Data(contentsOf: input.appendingPathComponent("foreground.rgba8"))
        guard pixels.count == size.width * size.height * 4 else {
            throw RuntimeError.invalidInput("Paint foreground size and RGBA byte count disagree")
        }
        let rgb = try PaintConditionPixels.compositeOnWhite(Array(pixels))
        return try PaintConditionPixels.resizeRGB(rgb, width: size.width, height: size.height, outputSize: 512)
    }

    public static func run(input: URL, output: URL, progress: (String) throws -> Void) throws {
        let destination = try PaintFixtureOutput(output)
        let mesh = try PaintMeshFixture(input: input)
        guard mesh.cameras.elevations == PaintGeometry.cameras.map(\.elevation),
              mesh.cameras.azimuths == PaintGeometry.cameras.map(\.azimuth) else {
            throw RuntimeError.invalidInput("Unexpected Paint camera order")
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw RuntimeError.missingRasterizer }
        try progress("render_start")
        let rgb = try reference(input: input)
        let maps = try PaintGeometry.render(device: device, vertices: mesh.vertices, faces: mesh.faces)
        try progress("render_end")
        let positions = MLXArray(maps.positions, [6, 512, 512, 3])
        let rotary = try PaintConditionTensors.rotary(positions: positions, device: device)
        try progress("rotary_end")
        var outputArrays = ["rgb": MLXArray(rgb + maps.normals + maps.positions, [13, 512, 512, 3])]
        for (length, pair) in rotary {
            outputArrays["cos_\(length)"] = pair.cos
            outputArrays["sin_\(length)"] = pair.sin
        }
        try destination.publish(outputArrays)
    }
}
