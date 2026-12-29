import Foundation
import Hunyuan3DKit

struct PaintMeshFixture {
    struct Cameras: Decodable {
        let elevations: [Double]
        let azimuths: [Double]
        let bake_weights: [Float]
    }

    private static func readWords<T>(_ url: URL, as type: T.Type, components: Int) throws -> [T] {
        let bytes = try Data(contentsOf: url)
        let stride = MemoryLayout<T>.stride
        guard !bytes.isEmpty, bytes.count.isMultiple(of: components * stride) else {
            throw RuntimeError.invalidInput("Invalid Paint mesh fixture \(url.lastPathComponent)")
        }
        return bytes.withUnsafeBytes { data in
            (0..<(data.count / stride)).map { data.loadUnaligned(fromByteOffset: $0 * stride, as: T.self) }
        }
    }

    let vertices: [SIMD3<Float>]
    let faces: [Int32]
    let uv: [SIMD2<Float>]
    let cameras: Cameras

    init(input: URL) throws {
        let xyz = try Self.readWords(input.appendingPathComponent("vertices.f32"), as: Float.self, components: 3)
        faces = try Self.readWords(input.appendingPathComponent("faces.i32"), as: Int32.self, components: 3)
        let coords = try Self.readWords(input.appendingPathComponent("uv.f32"), as: Float.self, components: 2)
        vertices = stride(from: 0, to: xyz.count, by: 3).map { SIMD3(xyz[$0], xyz[$0 + 1], xyz[$0 + 2]) }
        uv = stride(from: 0, to: coords.count, by: 2).map { SIMD2(coords[$0], coords[$0 + 1]) }
        cameras = try JSONDecoder().decode(Cameras.self,
            from: Data(contentsOf: input.appendingPathComponent("cameras.json")))
        guard vertices.count == uv.count, cameras.elevations.count == 6, cameras.azimuths.count == 6,
              cameras.bake_weights.count == 6 else {
            throw RuntimeError.invalidInput("Expected a UV mesh and six Paint cameras")
        }
    }
}
