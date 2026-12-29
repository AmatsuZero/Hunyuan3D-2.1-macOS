import Foundation
import Hunyuan3DKit
import Metal

public enum PaintBakeFixture {
    private struct Cameras: Decodable {
        let elevations: [Double]
        let azimuths: [Double]
        let bake_weights: [Float]
    }

    private static func readWords<T>(_ url: URL, as type: T.Type, components: Int) throws -> [T] {
        let bytes = try Data(contentsOf: url)
        let stride = MemoryLayout<T>.stride
        guard !bytes.isEmpty, bytes.count.isMultiple(of: components * stride) else {
            throw RuntimeError.invalidInput("Invalid Paint bake fixture \(url.lastPathComponent)")
        }
        return bytes.withUnsafeBytes { data in
            (0..<(data.count / stride)).map { data.loadUnaligned(fromByteOffset: $0 * stride, as: T.self) }
        }
    }

    public static func run(input: URL, output: URL, progress: (String) throws -> Void) throws {
        let xyz = try readWords(input.appendingPathComponent("vertices.f32"), as: Float.self, components: 3)
        let faces = try readWords(input.appendingPathComponent("faces.i32"), as: Int32.self, components: 3)
        let coords = try readWords(input.appendingPathComponent("uv.f32"), as: Float.self, components: 2)
        let vertices = stride(from: 0, to: xyz.count, by: 3).map { SIMD3(xyz[$0], xyz[$0 + 1], xyz[$0 + 2]) }
        let uv = stride(from: 0, to: coords.count, by: 2).map { SIMD2(coords[$0], coords[$0 + 1]) }
        let cameras = try JSONDecoder().decode(Cameras.self,
            from: Data(contentsOf: input.appendingPathComponent("cameras.json")))
        guard vertices.count == uv.count, cameras.elevations.count == 6, cameras.azimuths.count == 6,
              cameras.bake_weights.count == 6 else {
            throw RuntimeError.invalidInput("Expected a UV mesh and six Paint cameras")
        }
        func pixels(_ index: Int) throws -> [UInt8] {
            let bytes = try Data(contentsOf: input.appendingPathComponent("view_\(index).rgb8"))
            guard bytes.count == 512 * 512 * 3 else {
                throw RuntimeError.invalidInput("Expected a 512 square RGB8 view")
            }
            return Array(bytes)
        }
        let views = try (0..<6).map { index in
            try PaintTextureBaker.ViewPair(albedoRGB: pixels(index), materialRGB: pixels(index + 6),
                                           elevation: cameras.elevations[index], azimuth: cameras.azimuths[index],
                                           weight: cameras.bake_weights[index])
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw RuntimeError.missingRasterizer }
        let baker = try PaintTextureBaker(device: device, vertices: vertices, faces: faces,
                                          uv: uv, uvIndices: faces)
        let files = FileManager.default
        try files.createDirectory(at: output, withIntermediateDirectories: false)
        do {
            try progress("bake_start")
            let atlas = try baker.bake(views: views, checkpoint: progress)
            try progress("bake_end")
            for (name, bytes) in [("albedo.rgb8", atlas.albedoRGB), ("material.rgb8", atlas.materialRGB),
                                  ("coverage.u8", atlas.coverage)] {
                try Data(bytes).write(to: output.appendingPathComponent(name), options: .withoutOverwriting)
            }
            try PaintPBRExport.writeGLB(vertices: vertices, faces: faces, uv: uv, uvIndices: faces,
                                        atlas: atlas, to: output.appendingPathComponent("paint.glb"))
            try progress("export_end")
        } catch {
            try? files.removeItem(at: output)
            throw error
        }
    }
}
