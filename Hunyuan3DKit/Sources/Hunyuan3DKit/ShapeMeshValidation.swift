import simd

package enum ShapeMeshValidation {
    private struct EdgeUse {
        var count = 0
        var orientation = 0
    }

    package static func validate(points: [SIMD3<Float>], indices: [UInt32]) throws {
        guard !points.isEmpty, !indices.isEmpty, indices.count.isMultiple(of: 3),
              points.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            throw RuntimeError.invalidInput("Shape mesh has empty or non-finite geometry")
        }
        var edges: [UInt64: EdgeUse] = [:]
        var volumeTimesSix: Double = 0
        for start in stride(from: 0, to: indices.count, by: 3) {
            let a = indices[start], b = indices[start + 1], c = indices[start + 2]
            guard Int(a) < points.count, Int(b) < points.count, Int(c) < points.count else {
                throw RuntimeError.invalidInput("Shape mesh index outside vertex buffer")
            }
            let p = SIMD3<Double>(points[Int(a)])
            let q = SIMD3<Double>(points[Int(b)])
            let r = SIMD3<Double>(points[Int(c)])
            guard simd_length_squared(simd_cross(q - p, r - p)) > 0 else {
                throw RuntimeError.invalidInput("Shape mesh contains a degenerate triangle")
            }
            volumeTimesSix += simd_dot(p, simd_cross(q, r))
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let edge = (UInt64(min(u, v)) << 32) | UInt64(max(u, v))
                edges[edge, default: EdgeUse()].count += 1
                edges[edge, default: EdgeUse()].orientation += u < v ? 1 : -1
            }
        }
        guard edges.values.allSatisfy({ $0.count == 2 && $0.orientation == 0 }) else {
            throw RuntimeError.invalidInput("Shape mesh has open edges or inconsistent winding")
        }
        guard volumeTimesSix.isFinite, volumeTimesSix > 0 else {
            throw RuntimeError.invalidInput("Shape mesh has non-positive signed volume")
        }
    }
}
