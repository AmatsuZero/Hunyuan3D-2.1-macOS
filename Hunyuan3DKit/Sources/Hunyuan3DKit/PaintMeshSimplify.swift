import Foundation
import NativeGeometry
import simd

/// Pure native mesh cleanup & simplification (MIT-licensed meshoptimizer, zero GPL).
public enum PaintMeshSimplify {
    public struct SimplifiedMesh: Sendable {
        public let vertices: [SIMD3<Float>]
        public let indices: [UInt32]
        public let originalFaceCount: Int
        public let simplifiedFaceCount: Int
    }

    public static func simplify(
        surface: ShapeSurface,
        targetFaceCount: Int,
        targetError: Float = 0.01
    ) throws -> SimplifiedMesh {
        try simplify(
            vertices: surface.points,
            indices: surface.indices,
            targetFaceCount: targetFaceCount,
            targetError: targetError
        )
    }

    public static func simplify(
        vertices: [SIMD3<Float>],
        indices: [UInt32],
        targetFaceCount: Int,
        targetError: Float = 0.01
    ) throws -> SimplifiedMesh {
        guard !vertices.isEmpty, !indices.isEmpty, indices.count.isMultiple(of: 3) else {
            throw ShapeEngineError.invalidInput("Mesh simplification requires a non-empty triangle mesh")
        }
        guard targetFaceCount >= 0, targetError.isFinite, targetError >= 0 else {
            throw ShapeEngineError.invalidInput("Invalid simplification target or error")
        }
        var positions = [Float]()
        positions.reserveCapacity(vertices.count * 3)
        for vertex in vertices {
            positions.append(vertex.x)
            positions.append(vertex.y)
            positions.append(vertex.z)
        }
        let targetIndexCount = UInt32(min(Int(UInt32.max), targetFaceCount * 3))
        var result = h3d_mesh_simplify_result()
        let status = positions.withUnsafeBufferPointer { posPtr in
            indices.withUnsafeBufferPointer { idxPtr in
                h3d_mesh_simplify(
                    posPtr.baseAddress, UInt32(vertices.count),
                    idxPtr.baseAddress, UInt32(indices.count),
                    targetIndexCount, targetError, &result
                )
            }
        }
        defer { h3d_mesh_simplify_free(&result) }
        guard status == 0, let posOut = result.positions, let idxOut = result.indices else {
            throw ShapeEngineError.runtimeFailure("meshoptimizer simplification failed with status \(status)")
        }

        let outVertexCount = Int(result.out_vertex_count)
        let outIndexCount = Int(result.out_index_count)
        var outVertices = [SIMD3<Float>]()
        outVertices.reserveCapacity(outVertexCount)
        for i in 0 ..< outVertexCount {
            outVertices.append(SIMD3<Float>(posOut[i * 3], posOut[i * 3 + 1], posOut[i * 3 + 2]))
        }
        var outIndices = [UInt32]()
        outIndices.reserveCapacity(outIndexCount)
        for i in 0 ..< outIndexCount {
            outIndices.append(idxOut[i])
        }
        return SimplifiedMesh(
            vertices: outVertices,
            indices: outIndices,
            originalFaceCount: indices.count / 3,
            simplifiedFaceCount: outIndexCount / 3
        )
    }
}
