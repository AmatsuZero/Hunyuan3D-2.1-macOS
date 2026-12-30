import Metal

enum RasterizerFixture {
    struct Receipt: Codable {
        let coveredPixels: Int
        let winningFaces: [Int32]
        let maxBarycentricError: Float
        let matchesExpected: Bool
    }

    enum Failure: Error {
        case buffer, kernel, command
    }

    static func run(device: any MTLDevice, library: any MTLLibrary) throws -> Receipt {
        func buffer<T>(_ data: [T]) throws -> any MTLBuffer {
            guard let result = data.withUnsafeBytes({ bytes -> (any MTLBuffer)? in
                guard let address = bytes.baseAddress else { return nil }
                return device.makeBuffer(bytes: address, length: bytes.count, options: .storageModeShared)
            }) else { throw Failure.buffer }
            return result
        }

        // Two triangles at the same depth. The deterministic pass must select face 1.
        let vertices = try buffer([SIMD4<Float>(-1, -1, 0, 1), SIMD4<Float>(1, -1, 0, 1),
                                   SIMD4<Float>(-1, 1, 0, 1)])
        let faces = try buffer([Int32(0), 1, 2, 0, 1, 2])
        let prior = try buffer([Float](repeating: 0, count: 9))
        let depth = try buffer([UInt32](repeating: .max, count: 9))
        let winners = try buffer([UInt32](repeating: .max, count: 9))
        let indices = try buffer([Int32](repeating: -1, count: 9))
        let barycentrics = try buffer([Float](repeating: -1, count: 27))
        // RasterParams: width, height, face count, depth offset bits, depth-prior flag.
        let params = try buffer([UInt32(3), 3, 2, 0, 0])
        guard let queue = device.makeCommandQueue(), let command = queue.makeCommandBuffer() else {
            throw Failure.command
        }

        func submit(_ name: String, _ buffers: [any MTLBuffer], threads: Int) throws {
            guard let function = library.makeFunction(name: name) else { throw Failure.kernel }
            let pipeline = try device.makeComputePipelineState(function: function)
            guard let encoder = command.makeComputeCommandEncoder() else { throw Failure.command }
            encoder.setComputePipelineState(pipeline)
            for (index, buffer) in buffers.enumerated() {
                encoder.setBuffer(buffer, offset: 0, index: index)
            }
            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            encoder.endEncoding()
        }

        try submit("rasterize_depth", [vertices, faces, prior, depth, params], threads: 2)
        try submit("assign_faces_tiebreak", [vertices, faces, prior, depth, winners, params], threads: 2)
        try submit("compute_barycentric", [vertices, faces, winners, indices, barycentrics, params], threads: 9)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw command.error ?? Failure.command }

        let ids = UnsafeBufferPointer(start: indices.contents().assumingMemoryBound(to: Int32.self), count: 9)
        let bary = barycentrics.contents().assumingMemoryBound(to: Float.self)
        var maxError: Float = 0
        var matchesFaces = true
        for pixel in ids.indices {
            let x = pixel % 3
            let y = pixel / 3
            let inside = x + y <= 2
            let expected: [Float] = inside ? [1 - Float(x + y) / 2, Float(x) / 2, Float(y) / 2] : [0, 0, 0]
            matchesFaces = matchesFaces && ids[pixel] == (inside ? 1 : 0)
            for channel in expected.indices {
                let actual = bary[pixel * 3 + channel]
                guard actual.isFinite else { throw Failure.command }
                maxError = max(maxError, abs(actual - expected[channel]))
            }
        }
        return Receipt(coveredPixels: ids.filter { $0 > 0 }.count, winningFaces: Array(ids),
                       maxBarycentricError: maxError, matchesExpected: matchesFaces && maxError <= 1e-6)
    }
}
