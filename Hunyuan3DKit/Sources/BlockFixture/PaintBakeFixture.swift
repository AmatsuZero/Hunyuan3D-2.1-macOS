import Foundation
import Hunyuan3DKit
import Metal

public enum PaintBakeFixture {
    public static func run(input: URL, output: URL, progress: (String) throws -> Void) throws {
        let mesh = try PaintMeshFixture(input: input)
        let cameras = mesh.cameras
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
        let baker = try PaintTextureBaker(device: device, vertices: mesh.vertices, faces: mesh.faces,
                                          uv: mesh.uv, uvIndices: mesh.faces)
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
            try PaintPBRExport.writeGLB(vertices: mesh.vertices, faces: mesh.faces, uv: mesh.uv, uvIndices: mesh.faces,
                                        atlas: atlas, to: output.appendingPathComponent("paint.glb"))
            try progress("export_end")
        } catch {
            try? files.removeItem(at: output)
            throw error
        }
    }
}
