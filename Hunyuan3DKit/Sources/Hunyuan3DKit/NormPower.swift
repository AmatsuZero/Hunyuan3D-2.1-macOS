import Foundation
import Metal
import MLX

/// The encoder follows the reference FP32 power operation for group variance.
final class NormPower {
    private let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let pipeline: any MTLComputePipelineState

    init() throws {
        guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
            throw RuntimeError.invalidInput("Metal unavailable")
        }
        self.device = gpu
        self.queue = queue
        let library = try loadPaintKernelLibrary(device: gpu)
        guard let kernel = library.makeFunction(name: "normPow") else {
            throw RuntimeError.invalidInput("normPow missing")
        }
        pipeline = try gpu.makeComputePipelineState(function: kernel)
    }

    func apply(_ centered: MLXArray) throws -> MLXArray {
        guard centered.dtype == .float32, centered.ndim == 5, centered.dim(0) == 1,
              centered.dim(3) == 32, centered.size <= 512 * 512 * 128 else {
            throw RuntimeError.invalidInput("Unexpected input \(centered.shape)")
        }
        return try autoreleasepool {
            let bytes = centered.size * MemoryLayout<Float>.size
            guard let source = centered.asMTLBuffer(device: device, noCopy: false),
                  source.length == bytes,
                  let dest = device.makeBuffer(length: bytes, options: .storageModeShared),
                  let command = queue.makeCommandBuffer(),
                  let encoder = command.makeComputeCommandEncoder() else {
                throw RuntimeError.invalidInput("Cannot create Metal buffers")
            }
            var exponent: Float = 2
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(source, offset: 0, index: 0)
            encoder.setBuffer(dest, offset: 0, index: 1)
            encoder.setBytes(&exponent, length: MemoryLayout<Float>.size, index: 2)
            encoder.dispatchThreads(MTLSize(width: centered.size, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw RuntimeError.invalidInput("normPow failed: \(String(describing: command.error))")
            }
            return withExtendedLifetime(dest) {
                let data = Data(bytesNoCopy: dest.contents(), count: bytes, deallocator: .none)
                return MLXArray(data, centered.shape, dtype: .float32)
            }
        }
    }
}
