import simd

/// CPU-only experiment for the shared 32-cell Shape volume. The face decision
/// agrees across adjacent cells. Interior ambiguities remain under evaluation.
enum FaceContour {
    struct Mesh {
        let points: [SIMD3<Double>]
        let triangles: [SIMD3<Int>]
    }

    enum Problem: Error {
        case invalidVolume, openContour, emptyMesh
    }

    private struct Edge: Hashable {
        let a: Int
        let b: Int

        init(_ a: Int, _ b: Int) {
            self.a = min(a, b)
            self.b = max(a, b)
        }
    }

    // Corner bits are x, y and z. All six faces are outward-wound.
    private static let faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
                                [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]

    static func extract(logits: [Float], resolution: Int, position: (Int) -> SIMD3<Float>) throws -> Mesh {
        let side = resolution + 1
        guard logits.count == side * side * side, logits.allSatisfy(\.isFinite) else {
            throw Problem.invalidVolume
        }
        let field = logits.map { $0 == 0 ? -0.00001 : Double($0) }
        let offsets = [0, 1, side, side + 1, side * side, side * side + 1,
                       side * side + side, side * side + side + 1]
        var points: [SIMD3<Double>] = []
        var triangles: [SIMD3<Int>] = []
        var pointByEdge: [Edge: Int] = [:]

        func vertex(on edge: Edge) -> Int {
            if let index = pointByEdge[edge] { return index }
            let fraction = field[edge.a] / (field[edge.a] - field[edge.b])
            let first = SIMD3<Double>(position(edge.a))
            let index = points.count
            points.append(first + (SIMD3<Double>(position(edge.b)) - first) * fraction)
            pointByEdge[edge] = index
            return index
        }

        for x in 0..<(side - 1) {
            for y in 0..<(side - 1) {
                for z in 0..<(side - 1) {
                    let origin = (x * side + y) * side + z
                    let corners = offsets.map { origin + $0 }
                    let positive = corners.filter { field[$0] > 0 }.count
                    guard positive > 0 && positive < 8 else { continue }
                    var successors: [Edge: Edge] = [:]
                    var orderedStarts: [Edge] = []
                    for face in faces {
                        for (start, end) in segments(face.map { corners[$0] }, field: field) {
                            guard successors.updateValue(end, forKey: start) == nil else {
                                throw Problem.openContour
                            }
                            orderedStarts.append(start)
                        }
                    }
                    for start in orderedStarts where successors[start] != nil {
                        var loop: [Int] = []
                        var edge = start
                        repeat {
                            loop.append(vertex(on: edge))
                            guard let next = successors.removeValue(forKey: edge) else {
                                throw Problem.openContour
                            }
                            edge = next
                        } while edge != start
                        guard loop.count >= 3 else { throw Problem.openContour }
                        if loop.count == 3 {
                            triangles.append(SIMD3(loop[0], loop[1], loop[2]))
                        } else {
                            let center = points.count
                            let sum = loop.reduce(SIMD3<Double>.zero) { $0 + points[$1] }
                            points.append(sum / Double(loop.count))
                            for i in loop.indices {
                                triangles.append(SIMD3(center, loop[i], loop[(i + 1) % loop.count]))
                            }
                        }
                    }
                }
            }
        }
        guard !triangles.isEmpty else { throw Problem.emptyMesh }
        return Mesh(points: points, triangles: triangles)
    }

    private static func segments(_ corners: [Int], field: [Double]) -> [(Edge, Edge)] {
        let values = corners.map { field[$0] }
        let crossing = (0..<4).filter { (values[$0] > 0) != (values[($0 + 1) % 4] > 0) }
        let pairs: [(Int, Int)]
        switch crossing.count {
        case 2:
            pairs = [(crossing[0], crossing[1])]
        case 4:
            let determinant = values[0] * values[2] - values[1] * values[3]
            let connectFirstDiagonal = determinant == 0
                ? min(corners[0], corners[2]) < min(corners[1], corners[3])
                : determinant > 0
            pairs = connectFirstDiagonal ? [(0, 1), (2, 3)] : [(0, 3), (1, 2)]
        default:
            return []
        }
        return pairs.map { first, second in
            let a = Edge(corners[first], corners[(first + 1) % 4])
            let b = Edge(corners[second], corners[(second + 1) % 4])
            return values[first] > 0 ? (b, a) : (a, b)
        }
    }
}
