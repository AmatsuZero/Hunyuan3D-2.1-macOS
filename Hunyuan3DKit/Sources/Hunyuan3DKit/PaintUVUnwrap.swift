import Foundation
import NativeGeometry
import simd

/// Pure native UV parameterization (MIT-licensed xatlas) bridging `ShapeSurface` to `PaintEngine`.
public enum PaintUVUnwrap {
    public struct UnwrappedMesh: Sendable {
        public let vertices: [SIMD3<Float>]
        public let faces: [Int32]
        public let uv: [SIMD2<Float>]
        public let atlasWidth: Int
        public let atlasHeight: Int
        public let chartCount: Int
    }

    public static func unwrap(surface: ShapeSurface) throws -> UnwrappedMesh {
        try unwrap(vertices: surface.points, faces: surface.indices)
    }

    public static func unwrap(vertices: [SIMD3<Float>], faces: [UInt32]) throws -> UnwrappedMesh {
        guard !vertices.isEmpty, !faces.isEmpty, faces.count.isMultiple(of: 3) else {
            throw RuntimeError.invalidInput("UV unwrap requires a non-empty triangle mesh")
        }
        guard vertices.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            throw RuntimeError.invalidInput("UV unwrap requires finite vertex coordinates")
        }
        guard faces.allSatisfy({ Int($0) < vertices.count }) else {
            throw RuntimeError.invalidInput("UV unwrap triangle index out of range")
        }

        var positions = [Float]()
        positions.reserveCapacity(vertices.count * 3)
        for vertex in vertices {
            positions.append(vertex.x)
            positions.append(vertex.y)
            positions.append(vertex.z)
        }

        var result = h3d_uv_unwrap_result()
        let status = positions.withUnsafeBufferPointer { posPtr in
            faces.withUnsafeBufferPointer { idxPtr in
                h3d_uv_unwrap(
                    posPtr.baseAddress, UInt32(vertices.count),
                    idxPtr.baseAddress, UInt32(faces.count),
                    &result
                )
            }
        }
        defer { h3d_uv_unwrap_free(&result) }
        guard status == 0,
              let mappingPtr = result.vertex_mapping,
              let indexPtr = result.indices,
              let uvPtr = result.uvs else {
            throw RuntimeError.invalidInput("xatlas UV unwrap failed with status \(status)")
        }

        let outVertexCount = Int(result.out_vertex_count)
        let outIndexCount = Int(result.out_index_count)
        guard outVertexCount > 0, outIndexCount > 0, outIndexCount.isMultiple(of: 3),
              outVertexCount <= Int(Int32.max) else {
            throw RuntimeError.invalidInput("xatlas produced invalid mesh dimensions")
        }

        var outVertices = [SIMD3<Float>]()
        outVertices.reserveCapacity(outVertexCount)
        var outUVs = [SIMD2<Float>]()
        outUVs.reserveCapacity(outVertexCount)
        for i in 0 ..< outVertexCount {
            let sourceIndex = Int(mappingPtr[i])
            guard sourceIndex < vertices.count else {
                throw RuntimeError.invalidInput("xatlas vertex mapping out of range")
            }
            outVertices.append(vertices[sourceIndex])
            let u = uvPtr[i * 2]
            let v = uvPtr[i * 2 + 1]
            guard u.isFinite, v.isFinite, (0...1).contains(u), (0...1).contains(v) else {
                throw RuntimeError.invalidInput("xatlas produced non-normalized UV coordinate")
            }
            outUVs.append(SIMD2<Float>(u, v))
        }

        var outFaces = [Int32]()
        outFaces.reserveCapacity(outIndexCount)
        for i in 0 ..< outIndexCount {
            let index = Int(indexPtr[i])
            guard index < outVertexCount else {
                throw RuntimeError.invalidInput("xatlas output index out of range")
            }
            outFaces.append(Int32(index))
        }

        return UnwrappedMesh(
            vertices: outVertices,
            faces: outFaces,
            uv: outUVs,
            atlasWidth: Int(result.atlas_width),
            atlasHeight: Int(result.atlas_height),
            chartCount: Int(result.chart_count)
        )
    }
}
