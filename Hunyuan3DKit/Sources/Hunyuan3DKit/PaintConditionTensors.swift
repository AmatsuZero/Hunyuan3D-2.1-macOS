import Foundation
import Metal
import MLX

package enum PaintConditionTensors {
    private static func voxels(_ rgb: MLXArray) throws -> [Int: MLXArray] {
        guard rgb.shape == [6, 512, 512, 3], rgb.dtype == .uint8 else {
            throw RuntimeError.invalidInput("Expected six Paint RGB8 position views")
        }
        let position = (rgb.asType(.float32) / Float(255)).asType(.float16).transposed(0, 3, 1, 2)
        let valid = notEqual(position, Float(1)).all(axis: 1, keepDims: true)
        let masked = which(valid, position, Float(0))
        var result: [Int: MLXArray] = [:]
        for grid in [64, 32, 16, 8] {
            let span = 512 / grid
            let tiles = masked.reshaped(6, 3, grid, span, grid, span).transposed(0, 2, 4, 1, 3, 5)
            let sum = tiles.asType(.float32).sum(axes: [4, 5]).asType(.float16)
            let average: MLXArray
            if grid == 64 {
                let maskTiles = valid.reshaped(6, 1, grid, span, grid, span).transposed(0, 2, 4, 1, 3, 5)
                let counts = maskTiles.sum(axes: [4, 5]).asType(.float16)
                let sufficientlyCovered = counts .>= Float(span * span / 16)
                average = which(sufficientlyCovered, sum / maximum(counts, Float(1)), Float(0))
            } else {
                // The original first pass rewrites invalid pixels to zero before the coarser scales.
                average = sum / Float(span * span)
            }
            let indices = round(clip(average, min: Float(0), max: Float(1)) * Float(grid * 8 - 1))
                .asType(.int32).reshaped(6 * grid * grid, 3)
            eval(indices)
            result[grid] = indices
        }
        return result
    }

    private static func frequencies(device: any MTLDevice) throws -> (xy: MLXArray, z: MLXArray) {
        guard let queue = device.makeCommandQueue() else {
            throw RuntimeError.invalidInput("Missing Paint rotary Metal command queue")
        }
        let library = try loadPaintKernelLibrary(device: device)
        guard let function = library.makeFunction(name: "rotaryFrequencies") else {
            throw RuntimeError.invalidInput("Missing rotaryFrequencies kernel")
        }
        let pipeline = try device.makeComputePipelineState(function: function)
        func generate(_ dimension: Int) throws -> MLXArray {
            var count = UInt32(dimension / 2)
            var base: Float = 10_000
            let bytes = Int(count) * MemoryLayout<Float>.stride
            guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared),
                  let command = queue.makeCommandBuffer(),
                  let encoder = command.makeComputeCommandEncoder() else {
                throw RuntimeError.invalidInput("Cannot allocate Paint rotary resources for dimension \(dimension)")
            }
            encoder.setComputePipelineState(pipeline)
            encoder.setBytes(&base, length: MemoryLayout<Float>.stride, index: 0)
            encoder.setBuffer(buffer, offset: 0, index: 1)
            encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 2)
            let size = MTLSize(width: Int(count), height: 1, depth: 1)
            encoder.dispatchThreads(size, threadsPerThreadgroup: size)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw command.error ?? RuntimeError.invalidInput("Paint rotary dispatch failed for dimension \(dimension)")
            }
            return MLXArray(Data(bytes: buffer.contents(), count: bytes), [Int(count)], dtype: .float32)
        }
        return try (generate(24), generate(16))
    }

    package static func rotary(positions: MLXArray, device: any MTLDevice) throws
        -> [Int: (cos: MLXArray, sin: MLXArray)] {
        let voxels = try voxels(positions)
        let inverse = try frequencies(device: device)
        var result: [Int: (cos: MLXArray, sin: MLXArray)] = [:]
        for (grid, indices) in voxels {
            let coordinates = arange(grid * 8, dtype: .float32).expandedDimensions(axis: 1)
            let xy = coordinates * inverse.xy
            let z = coordinates * inverse.z
            let phase = concatenated([xy[indices[0..., 0]], xy[indices[0..., 1]], z[indices[0..., 2]]], axis: 1)
            let count = indices.dim(0)
            let cosines = broadcast(repeated(cos(phase), count: 2, axis: 1), to: [6, count, 64])
            let sines = broadcast(repeated(sin(phase), count: 2, axis: 1), to: [6, count, 64])
            eval(cosines, sines)
            result[count] = (cosines, sines)
        }
        return result
    }
}
