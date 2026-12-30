import Foundation
import Metal
import MLX

final class ReferenceGelu {
    private let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let pipeline: any MTLComputePipelineState
    private(set) var calls = 0

    init() throws {
        guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
            throw RuntimeError.invalidInput("Metal unavailable")
        }
        let library = try loadPaintKernelLibrary(device: gpu)
        guard let kernel = library.makeFunction(name: "referenceGelu") else {
            throw RuntimeError.invalidInput("Missing referenceGelu kernel")
        }
        self.device = gpu
        self.queue = queue
        pipeline = try gpu.makeComputePipelineState(function: kernel)
    }

    func apply(_ ff: MLXArray) throws -> MLXArray {
        guard ff.dtype == .float32, ff.ndim == 3, ff.dim(-1) % 2 == 0, ff.size > 0,
              ff.size <= Int(UInt32.max) else {
            throw RuntimeError.invalidInput("Invalid FP32 reference projection")
        }
        eval(ff)
        let count = ff.size / 2
        let bytes = count * MemoryLayout<Float>.stride
        let shape = [ff.dim(0), ff.dim(1), ff.dim(-1) / 2]
        let result: MLXArray = try autoreleasepool {
            guard let input = ff.asMTLBuffer(device: device, noCopy: false), input.length == bytes * 2,
                  let output = device.makeBuffer(length: bytes, options: .storageModeShared),
                  let command = queue.makeCommandBuffer(),
                  let encoder = command.makeComputeCommandEncoder() else {
                throw RuntimeError.invalidInput("Cannot allocate reference GELU buffers")
            }
            var width = UInt32(shape[2])
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBuffer(output, offset: 0, index: 1)
            encoder.setBytes(&width, length: MemoryLayout<UInt32>.size, index: 2)
            encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw RuntimeError.invalidInput("referenceGelu failed \(String(describing: command.error))")
            }
            return MLXArray(Data(bytes: output.contents(), count: bytes), shape, dtype: .float32)
        }
        calls += 1
        return result
    }
}
