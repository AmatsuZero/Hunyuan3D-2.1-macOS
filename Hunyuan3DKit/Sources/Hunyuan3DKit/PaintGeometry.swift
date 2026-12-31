import Foundation
import Metal

/// Six Quality views in the same order as the VAE inputs and the Paint scheduler.
package enum PaintGeometry {
    package static let cameras: [(elevation: Double, azimuth: Double)] = [
        (0, 0), (0, 90), (0, 180), (0, 270), (90, 0), (-90, 180),
    ]

    package static func render(device: any MTLDevice, vertices: [SIMD3<Float>], faces: [Int32]) throws
        -> (normals: [UInt8], positions: [UInt8]) {
        let renderer = try PaintViewRenderer(device: device, library: loadPaintKernelLibrary(device: device),
                                             vertices: vertices, faces: faces, conditioning: true)
        let normalized = renderer.vertices
        let positions = normalized.map { 0.5 - $0 / Float(1.15) }
        let normals = stride(from: 0, to: faces.count, by: 3).map { index in
            let a = normalized[Int(faces[index])]
            let ab = normalized[Int(faces[index + 1])] - a
            let ac = normalized[Int(faces[index + 2])] - a
            // Scalar order matters at the RGB8 quantization boundary.
            let normal = SIMD3(ab.y * ac.z - ab.z * ac.y,
                               ab.z * ac.x - ab.x * ac.z,
                               ab.x * ac.y - ab.y * ac.x)
            let length = sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z)
            return (normal / max(length, 1e-12) + 1) * 0.5
        }

        var normalViews: [UInt8] = []
        var positionViews: [UInt8] = []
        let size = 1024
        let outputSize = 512
        normalViews.reserveCapacity(cameras.count * outputSize * outputSize * 3)
        positionViews.reserveCapacity(cameras.count * outputSize * outputSize * 3)
        for angles in cameras {
            // Drain the Metal command and its buffers after consuming this view.
            try autoreleasepool {
                let camera = try PaintViewRenderer.Camera(elevation: angles.elevation, azimuth: angles.azimuth)
                let raster = try renderer.rasterize(clip: normalized.map(camera.clip), width: size, height: size)
                var normalRGB = [UInt8](repeating: 255, count: size * size * 3)
                var positionRGB = normalRGB
                for pixel in raster.faceIDs.indices where raster.faceIDs[pixel] > 0 {
                    let face = Int(raster.faceIDs[pixel]) - 1
                    let w = raster.weights(pixel)
                    guard w.x.isFinite, w.y.isFinite, w.z.isFinite else { continue }
                    let p = w.x * positions[Int(faces[3 * face])]
                          + w.y * positions[Int(faces[3 * face + 1])]
                          + w.z * positions[Int(faces[3 * face + 2])]
                    for channel in 0..<3 {
                        normalRGB[3 * pixel + channel] = rgb8(normals[face][channel])
                        positionRGB[3 * pixel + channel] = rgb8(p[channel])
                    }
                }
                normalViews += try PaintConditionPixels.resizeRGB(normalRGB, width: size, height: size,
                                                                   outputSize: outputSize)
                positionViews += try PaintConditionPixels.resizeRGB(positionRGB, width: size, height: size,
                                                                     outputSize: outputSize)
            }
        }
        return (normalViews, positionViews)
    }

    private static func rgb8(_ value: Float) -> UInt8 {
        UInt8(min(255, max(0, value * 255)))
    }
}
