import Foundation
import MLX
import simd

/// Dense low-resolution isosurface for the first offline Shape Only PoC.
public struct ShapeSurface {
    public let points: [SIMD3<Float>]
    public let indices: [UInt32]

    public init(decoder: ShapeVAE.VolumeDecoder, resolution: Int, chunkSize: Int = 1024,
                didEvaluateChunk: ((Int, Int) throws -> Void)? = nil) throws {
        try self.init(decoder: decoder, resolution: resolution, chunkSize: chunkSize, willExtract: nil,
                      didEvaluateChunk: didEvaluateChunk)
    }

    init(decoder: ShapeVAE.VolumeDecoder, resolution: Int, chunkSize: Int = 1024,
                willExtract: (() throws -> Void)?,
                didEvaluateChunk: ((Int, Int) throws -> Void)? = nil) throws {
        let logits = try Self.sample(decoder: decoder, resolution: resolution, chunkSize: chunkSize,
                                     didEvaluateChunk: didEvaluateChunk)
        try willExtract?()
        try self.init(logits: logits, resolution: resolution)
    }

    package static func sample(decoder: ShapeVAE.VolumeDecoder, resolution: Int, chunkSize: Int = 1024,
                               didEvaluateChunk: ((Int, Int) throws -> Void)? = nil) throws -> [Float] {
        guard (16...80).contains(resolution), (1...4096).contains(chunkSize) else {
            throw RuntimeError.invalidInput("Shape surface resolution or chunk size outside PoC limits")
        }
        let grid = Grid(resolution: resolution, bounds: 1.01)
        var logits: [Float] = []
        logits.reserveCapacity(grid.count)
        for start in stride(from: 0, to: grid.count, by: chunkSize) {
            let end = min(start + chunkSize, grid.count)
            let coordinates = grid.coordinates(start..<end)
            let queries = MLXArray(coordinates, [1, end - start, 3])
            logits.append(contentsOf: try decoder.query(queries).asArray(Float.self))
            try didEvaluateChunk?(end, grid.count)
        }
        return logits
    }

    package static func coordinates(resolution: Int) -> [Float] {
        let grid = Grid(resolution: resolution, bounds: 1.01)
        return grid.coordinates(0..<grid.count)
    }

    package init(logits: [Float], resolution: Int) throws {
        guard (16...80).contains(resolution) else {
            throw RuntimeError.invalidInput("Shape surface resolution outside PoC limits")
        }
        try self.init(logits: logits, grid: Grid(resolution: resolution, bounds: 1.01))
    }

    private init(logits: [Float], grid: Grid) throws {
        let mesh = try FaceContour.extract(logits: logits, resolution: grid.resolution, position: grid.position)
        points = mesh.points.map { SIMD3<Float>($0) }
        indices = mesh.triangles.flatMap { [UInt32($0.x), UInt32($0.y), UInt32($0.z)] }
    }

    public func writeGLB(to file: URL) throws {
        var binary = Data()
        var lower = points[0], upper = points[0]
        for p in points {
            lower = simd_min(lower, p)
            upper = simd_max(upper, p)
            binary.appendWord(p.x.bitPattern)
            binary.appendWord(p.y.bitPattern)
            binary.appendWord(p.z.bitPattern)
        }
        let indexOffset = binary.count
        for index in indices { binary.appendWord(index) }

        try writeEmbeddedGLB(document: [
            "asset": ["version": "2.0", "generator": "Hunyuan3DKit"],
            "scene": 0, "scenes": [["nodes": [0]]], "nodes": [["mesh": 0]],
            "meshes": [["primitives": [["attributes": ["POSITION": 0], "indices": 1, "mode": 4]]]],
            "buffers": [["byteLength": binary.count]],
            "bufferViews": [
                ["buffer": 0, "byteOffset": 0, "byteLength": indexOffset, "target": 34962],
                ["buffer": 0, "byteOffset": indexOffset, "byteLength": binary.count - indexOffset, "target": 34963],
            ],
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": points.count, "type": "VEC3",
                 "min": [lower.x, lower.y, lower.z], "max": [upper.x, upper.y, upper.z]],
                ["bufferView": 1, "componentType": 5125, "count": indices.count, "type": "SCALAR"],
            ],
        ], binary: binary, to: file)
    }
}

private struct Grid {
    let resolution: Int
    let bounds: Float
    var side: Int { resolution + 1 }
    var count: Int { side * side * side }

    func position(_ index: Int) -> SIMD3<Float> {
        let x = index / (side * side), y = index / side % side, z = index % side
        return SIMD3(Float(x), Float(y), Float(z)) * (2 * bounds / Float(resolution)) - SIMD3(repeating: bounds)
    }

    func coordinates(_ range: Range<Int>) -> [Float] {
        var result: [Float] = []
        result.reserveCapacity(range.count * 3)
        for index in range {
            let point = position(index)
            result.append(contentsOf: [point.x, point.y, point.z])
        }
        return result
    }
}

func writeEmbeddedGLB(document: [String: Any], binary: Data, to file: URL) throws {
    var json = try JSONSerialization.data(withJSONObject: document, options: .sortedKeys)
    while json.count % 4 != 0 { json.append(0x20) }
    let binSize = (binary.count + 3) & ~3
    guard let length = UInt32(exactly: 28 + json.count + binSize) else {
        throw RuntimeError.invalidInput("GLB exceeds its maximum file size")
    }
    var glb = Data()
    glb.appendWord(0x46546C67)
    glb.appendWord(2)
    glb.appendWord(length)
    glb.appendWord(UInt32(json.count))
    glb.appendWord(0x4E4F534A)
    glb.append(json)
    glb.appendWord(UInt32(binSize))
    glb.appendWord(0x004E4942)
    glb.append(binary)
    glb.append(contentsOf: repeatElement(0, count: binSize - binary.count))
    try glb.write(to: file, options: .withoutOverwriting)
}

extension Data {
    mutating func appendWord(_ word: UInt32) {
        var littleEndian = word.littleEndian
        Swift.withUnsafeBytes(of: &littleEndian) { append(contentsOf: $0) }
    }
}
