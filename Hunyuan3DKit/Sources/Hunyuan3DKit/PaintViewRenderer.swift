import Foundation
import Metal
import simd

/// Orthographic projection and UV rasterization for Paint.
/// Vertices and triangle indices use the same ordered geometry as Paint's UV mesh.
final class PaintViewRenderer {
    struct Raster {
        let faceIDs: [Int32]
        let barycentrics: any MTLBuffer

        func weights(_ pixel: Int) -> SIMD3<Float> {
            let values = barycentrics.contents().assumingMemoryBound(to: Float.self)
            return SIMD3(values[3 * pixel], values[3 * pixel + 1], values[3 * pixel + 2])
        }
    }

    private let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let depth: any MTLComputePipelineState
    private let assign: any MTLComputePipelineState
    private let barycentric: any MTLComputePipelineState
    let vertices: [SIMD3<Float>]
    let faces: [Int32]
    private let indices: any MTLBuffer
    convenience init(device: any MTLDevice, vertices: [SIMD3<Float>], faces: [Int32]) throws {
        try self.init(device: device, library: loadPaintKernelLibrary(device: device), vertices: vertices, faces: faces)
    }

    init(device: any MTLDevice, library: any MTLLibrary, vertices source: [SIMD3<Float>],
         faces: [Int32], conditioning: Bool = false) throws {
        guard let first = source.first, !faces.isEmpty, source.count <= Int32.max, faces.count.isMultiple(of: 3),
              faces.count / 3 <= Int32.max, faces.allSatisfy({ $0 >= 0 && Int($0) < source.count }) else {
            throw RuntimeError.invalidInput("Invalid Paint mesh topology")
        }
        func paintAxis(_ p: SIMD3<Float>) -> SIMD3<Float> { SIMD3(-p.x, p.z, -p.y) }
        var lower = paintAxis(first)
        var upper = lower
        let oriented = source.map(paintAxis)
        for point in oriented {
            guard point.x.isFinite, point.y.isFinite, point.z.isFinite else {
                throw RuntimeError.invalidInput("Non-finite Paint vertex")
            }
            lower = simd_min(lower, point)
            upper = simd_max(upper, point)
        }
        let center = (upper + lower) / 2
        let radius = oriented.map { simd_length($0 - center) }.max() ?? 0
        guard radius.isFinite, radius > 0 else { throw RuntimeError.invalidInput("Invalid Paint mesh extent") }
        let scale: Float = 1.15
        // Quality conditions round the scale after division. Baking uses FP32 throughout.
        let factor = conditioning ? Float(1.15 / (2 * Double(radius))) : scale / (2 * radius)
        let normalized = oriented.map { ($0 - center) * factor }
        self.vertices = normalized
        self.faces = faces
        let prefix = conditioning ? "condition_" : ""
        func pipeline(_ name: String) throws -> any MTLComputePipelineState {
            guard let function = library.makeFunction(name: prefix + name) else { throw RuntimeError.missingRasterizer }
            return try device.makeComputePipelineState(function: function)
        }
        guard let queue = device.makeCommandQueue() else { throw RuntimeError.missingRasterizer }
        self.device = device
        self.queue = queue
        indices = try Self.buffer(device, faces)
        depth = try pipeline("rasterize_depth")
        assign = try pipeline("assign_faces_tiebreak")
        barycentric = try pipeline("compute_barycentric")
    }

    func rasterize(clip: [SIMD4<Float>], width: Int, height: Int, uvIndices: [Int32]? = nil) throws -> Raster {
        guard width >= 2, height >= 2, width <= Int32.max, height <= Int32.max,
              width <= Int(Int32.max) / height else {
            throw RuntimeError.invalidInput("Invalid Paint raster extent")
        }
        let triangleBuffer = try uvIndices.map { try Self.buffer(device, $0) } ?? indices
        let vtx = try Self.buffer(device, clip)
        let count = width * height
        let noPrior = try Self.buffer(device, [Float(0)])
        let planeBytes = count * MemoryLayout<UInt32>.stride
        guard planeBytes * 3 <= device.maxBufferLength,
              let depths = device.makeBuffer(length: planeBytes, options: .storageModeShared),
              let winners = device.makeBuffer(length: planeBytes, options: .storageModeShared),
              let ids = device.makeBuffer(length: planeBytes, options: .storageModeShared),
              let bary = device.makeBuffer(length: planeBytes * 3, options: .storageModeShared) else {
            throw RuntimeError.invalidInput("Cannot allocate Paint rasterizer planes")
        }
        depths.contents().initializeMemory(as: UInt32.self, repeating: .max, count: count)
        winners.contents().initializeMemory(as: UInt32.self, repeating: .max, count: count)
        let faceCount = faces.count / 3
        let params = try Self.buffer(device, [UInt32(width), UInt32(height), UInt32(faceCount), 0, 0])
        guard let command = queue.makeCommandBuffer() else { throw RuntimeError.missingRasterizer }
        func submit(_ pipeline: any MTLComputePipelineState, _ buffers: [any MTLBuffer], count: Int) throws {
            guard let encoder = command.makeComputeCommandEncoder() else { throw RuntimeError.missingRasterizer }
            encoder.setComputePipelineState(pipeline)
            for (index, buffer) in buffers.enumerated() {
                encoder.setBuffer(buffer, offset: 0, index: index)
            }
            encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup:
                MTLSize(width: min(256, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            encoder.endEncoding()
        }
        try submit(depth, [vtx, triangleBuffer, noPrior, depths, params], count: faceCount)
        try submit(assign, [vtx, triangleBuffer, noPrior, depths, winners, params], count: faceCount)
        try submit(barycentric, [vtx, triangleBuffer, winners, ids, bary, params], count: count)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw command.error ?? RuntimeError.missingRasterizer }

        let faceIDs = Array(UnsafeBufferPointer(start: ids.contents().assumingMemoryBound(to: Int32.self), count: count))
        guard faceIDs.allSatisfy({ $0 >= 0 && Int($0) <= faceCount }) else {
            throw RuntimeError.invalidInput("Invalid rasterizer face index")
        }
        return Raster(faceIDs: faceIDs, barycentrics: bary)
    }

    struct Camera {
        let x: SIMD4<Float>
        let y: SIMD4<Float>
        let z: SIMD4<Float>
        static let xyScale = Float(2.0 / 1.2)

        init(elevation: Double, azimuth: Double) throws {
            guard elevation.isFinite, azimuth.isFinite else {
                throw RuntimeError.invalidInput("Invalid Paint camera angles")
            }
            let elev = -elevation * (.pi / 180)
            let azim = (azimuth + 90) * (.pi / 180)
            // Keep the tiny horizontal components at ±90° to match the baseline pole views.
            let eye = 1.45 * SIMD3(cos(elev) * cos(azim), cos(elev) * sin(azim), sin(elev))
            let look = simd_normalize(-eye)
            let right = simd_normalize(simd_cross(look, SIMD3(0, 0, 1)))
            let up = simd_normalize(simd_cross(right, look))
            guard right.x.isFinite, up.x.isFinite else {
                throw RuntimeError.invalidInput("Invalid Paint camera basis")
            }
            func row(_ axis: SIMD3<Double>) -> SIMD4<Float> {
                SIMD4(Float(axis.x), Float(axis.y), Float(axis.z), Float(-simd_dot(axis, eye)))
            }
            x = row(right)
            y = row(up)
            z = row(-look)
        }

        func clip(_ vertex: SIMD3<Float>) -> SIMD4<Float> {
            let p = SIMD4(vertex.x, vertex.y, vertex.z, 1)
            return SIMD4(simd_dot(x, p) * Self.xyScale, simd_dot(y, p) * Self.xyScale,
                         simd_dot(z, p) * Float(-2.0 / 99.9) + Float(-100.1 / 99.9), 1)
        }
    }

    private static func buffer<T>(_ device: any MTLDevice, _ array: [T]) throws -> any MTLBuffer {
        guard let buffer = array.withUnsafeBytes({ bytes -> (any MTLBuffer)? in
            guard let start = bytes.baseAddress, bytes.count <= device.maxBufferLength else { return nil }
            return device.makeBuffer(bytes: start, length: bytes.count, options: .storageModeShared)
        }) else { throw RuntimeError.invalidInput("Cannot allocate Paint rasterizer buffer") }
        return buffer
    }
}
