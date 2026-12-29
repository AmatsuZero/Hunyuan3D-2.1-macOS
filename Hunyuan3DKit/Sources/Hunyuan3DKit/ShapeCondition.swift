import CoreGraphics
import Foundation
import ImageIO
import MLX
import TextureProcessing

/// DINOv2-Large conditioning as used by Hunyuan3D 2.1 Shape.
public struct ShapeCondition {
    private let weights: ModelWeights

    public init(safetensors source: URL) throws {
        weights = try ModelWeights(safetensors: source)
    }

    public func encode(foreground: URL) throws -> MLXArray {
        try encode(pixelValues: Self.pixelValues(foreground: foreground))
    }

    public func encode(pixelValues: MLXArray) throws -> MLXArray {
        guard pixelValues.shape == [1, 3, 518, 518] else {
            throw RuntimeError.invalidInput("Shape DINOv2 expects [1,3,518,518] pixels")
        }
        let embedding = weights.scoped(to: "embeddings")
        let prefix = "patch_embeddings.projection"
        let patchWeights = try embedding.tensor(prefix + ".weight").transposed(0, 2, 3, 1)
        let patchBias = try embedding.tensor(prefix + ".bias")
        let pixels = pixelValues.asType(.float16).transposed(0, 2, 3, 1)
        let patches = conv2d(pixels, patchWeights, stride: 14) + patchBias
        let tokens = try concatenated([embedding.tensor("cls_token"), patches.reshaped(1, -1, 1024)], axis: 1)
        var hidden = try tokens + embedding.tensor("position_embeddings").asType(.float16)

        for index in 0..<24 {
            let layer = weights.scoped(to: "encoder.layer.\(index)")
            let normalized = try layer.norm("norm1", hidden, eps: 1e-6)
            let projections = layer.scoped(to: "attention.attention")
            let q = try headLayout(projections.linear("query", normalized), heads: 16)
            let k = try headLayout(projections.linear("key", normalized), heads: 16)
            let v = try headLayout(projections.linear("value", normalized), heads: 16)
            let attended = try layer.linear("attention.output.dense", attention(q, k, v))
            hidden = try hidden + attended * layer.tensor("layer_scale1.lambda1")
            let ff = try layer.linear("mlp.fc1", layer.norm("norm2", hidden, eps: 1e-6))
            let activation = ff * Float(0.5) * (Float(1) + erf(ff * Float(1 / sqrt(2.0))))
            hidden = try hidden + layer.linear("mlp.fc2", activation) * layer.tensor("layer_scale2.lambda1")
            eval(hidden)
        }
        let result = try weights.norm("layernorm", hidden, eps: 1e-6)
        eval(result)
        return result
    }

    /// Decode an already segmented foreground and reuse the native resize operators.
    public static func pixelValues(foreground url: URL) throws -> MLXArray {
        guard let reader = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(reader, 0, nil) else {
            throw RuntimeError.invalidInput("Could not decode Shape foreground")
        }
        return try pixelValues(foreground: image)
    }

    package static func pixelValues(foreground image: CGImage) throws -> MLXArray {
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw RuntimeError.invalidInput("Could not create the Shape foreground color space")
        }
        let width = image.width, height = image.height, canvas = max(width, height)
        guard (2...4096).contains(canvas), min(width, height) >= 2 else {
            throw RuntimeError.invalidInput("Shape foreground dimensions outside 2…4096")
        }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        try rgba.withUnsafeMutableBytes { bytes in
            let options = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
            guard let context = CGContext(data: bytes.baseAddress, width: width, height: height,
                                          bitsPerComponent: 8, bytesPerRow: width * 4, space: colorSpace,
                                          bitmapInfo: options) else {
                throw RuntimeError.invalidInput("Could not allocate Shape foreground pixels")
            }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        var left = width, right = -1, top = height, bottom = -1
        for y in 0..<height {
            for x in 0..<width where rgba[(y * width + x) * 4 + 3] != 0 {
                left = min(left, x)
                right = max(right, x)
                top = min(top, y)
                bottom = max(bottom, y)
            }
        }
        let w = right - left, h = bottom - top
        guard w > 0, h > 0 else { throw RuntimeError.invalidInput("Empty Shape foreground") }
        let scale = Double(Int(Double(canvas) * 0.85)) / Double(max(w, h))
        let resizedWidth = Int(Double(w) * scale), resizedHeight = Int(Double(h) * scale)
        guard resizedWidth > 0, resizedHeight > 0 else {
            throw RuntimeError.invalidInput("Shape foreground is too thin")
        }
        var crop: [UInt8] = []
        crop.reserveCapacity(w * h * 4)
        for y in top..<bottom {
            for x in left..<right {
                let index = (y * width + x) * 4
                let alpha = Int(rgba[index + 3])
                for channel in 0..<3 {
                    let value = Int(rgba[index + channel])
                    crop.append(alpha == 0 ? 0 : UInt8(min(255, (255 * value + alpha / 2) / alpha)))
                }
                crop.append(UInt8(alpha))
            }
        }
        var resized = [UInt8](repeating: 0, count: resizedWidth * resizedHeight * 4)
        guard area_rgba8(crop, Int32(w), Int32(h), &resized, Int32(resizedWidth), Int32(resizedHeight)) == 0 else {
            throw RuntimeError.invalidInput("Shape foreground area resize failed")
        }
        let offsetX = (canvas - resizedWidth) / 2, offsetY = (canvas - resizedHeight) / 2
        var rgb = [UInt8](repeating: 255, count: canvas * canvas * 3)
        for y in 0..<resizedHeight {
            for x in 0..<resizedWidth {
                let source = (y * resizedWidth + x) * 4
                let destination = ((y + offsetY) * canvas + x + offsetX) * 3
                let alpha = Float(resized[source + 3]) / 255
                for channel in 0..<3 {
                    rgb[destination + channel] = UInt8(min(255, Float(resized[source + channel]) * alpha
                        + 255 * (1 - alpha)))
                }
            }
        }
        var recentered = [UInt8](repeating: 0, count: 512 * 512 * 3)
        guard cubic_rgb8(rgb, Int32(canvas), Int32(canvas), &recentered, 512, 512) == 0 else {
            throw RuntimeError.invalidInput("Shape foreground cubic resize failed")
        }
        let unit = recentered.map { Float($0) * (1 / 255) }
        var normalized = [Float](repeating: 0, count: 518 * 518 * 3)
        guard linear_rgb32(unit, 512, 512, &normalized, 518, 518) == 0 else {
            throw RuntimeError.invalidInput("Shape foreground bilinear resize failed")
        }
        let mean: [Float] = [0.485, 0.456, 0.406], deviation: [Float] = [0.229, 0.224, 0.225]
        for index in normalized.indices {
            let channel = index % 3
            normalized[index] = (normalized[index] - mean[channel]) / deviation[channel]
        }
        return MLXArray(normalized, [1, 518, 518, 3]).transposed(0, 3, 1, 2)
    }
}
