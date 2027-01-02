import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
#if canImport(Vision)
import Vision
#endif

/// Zero-weight native foreground segmentation powered by Vision on iOS 17+ / macOS 14+.
///
/// Preserves existing pixels unchanged when the input image already carries a meaningful
/// alpha matte (minimum alpha < 255 and maximum alpha > 0), matching `mlx_foreground.py`.
public enum ForegroundSegmenter {
    /// Returns true if the image has both transparent and non-transparent pixels.
    public static func hasMeaningfulAlpha(in image: CGImage) throws -> Bool {
        let width = image.width, height = image.height
        guard width > 0, height > 0 else {
            throw ShapeEngineError.invalidInput("Image has zero dimension")
        }
        let rgba = try renderRGBA8(image)
        var low: UInt8 = 255
        var high: UInt8 = 0
        for index in stride(from: 3, to: rgba.count, by: 4) {
            let a = rgba[index]
            if a < low { low = a }
            if a > high { high = a }
            if low < 255 && high > 0 {
                return true
            }
        }
        return false
    }

    /// Segment a file URL into an RGBA `CGImage`. Preserves original pixels if alpha is already meaningful.
    public static func segment(imageURL: URL) throws -> CGImage {
        guard FileManager.default.fileExists(atPath: imageURL.path) else {
            throw ShapeEngineError.missingFile(imageURL.path)
        }
        guard let source = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw ShapeEngineError.invalidInput("Could not decode image at \(imageURL.lastPathComponent)")
        }
        return try segment(image: image)
    }

    /// Segment a `CGImage` into an RGBA `CGImage` using `VNGenerateForegroundInstanceMaskRequest`.
    ///
    /// Throws `ShapeEngineError.visionUnavailable` on unsupported environments (including
    /// iOS Simulator builds where Vision foreground instance segmentation is unavailable).
    public static func segment(image: CGImage) throws -> CGImage {
        let width = image.width, height = image.height
        guard width >= 2, height >= 2, max(width, height) <= 4096 else {
            throw ShapeEngineError.invalidInput("Image dimensions \(width)x\(height) outside 2...4096")
        }
        if try hasMeaningfulAlpha(in: image) {
            return image
        }

        #if targetEnvironment(simulator)
        throw ShapeEngineError.visionUnavailable(
            "VNGenerateForegroundInstanceMaskRequest requires a physical iOS device"
        )
        #elseif canImport(Vision)
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        do {
            try handler.perform([request])
        } catch {
            throw ShapeEngineError.visionUnavailable(
                "Vision foreground request failed: \(error.localizedDescription)"
            )
        }
        guard let observation = request.results?.first, !observation.allInstances.isEmpty else {
            throw ShapeEngineError.invalidInput("No foreground subject detected in image")
        }

        let maskBuffer: CVPixelBuffer
        do {
            maskBuffer = try observation.generateScaledMaskForImage(
                forInstances: observation.allInstances,
                from: handler
            )
        } catch {
            throw ShapeEngineError.visionUnavailable(
                "Vision foreground mask generation failed: \(error.localizedDescription)"
            )
        }

        let mask = try copyMaskAlpha8(maskBuffer, expectedWidth: width, expectedHeight: height)
        var rgba = try renderRGBA8(image)
        for i in 0 ..< (width * height) {
            let alpha = mask[i]
            let base = i * 4
            // Premultiply RGB by the generated alpha mask for consistent CGImage drawing.
            let factor = Float(alpha) / 255.0
            rgba[base] = UInt8(min(255, max(0, Int((Float(rgba[base]) * factor).rounded()))))
            rgba[base + 1] = UInt8(min(255, max(0, Int((Float(rgba[base + 1]) * factor).rounded()))))
            rgba[base + 2] = UInt8(min(255, max(0, Int((Float(rgba[base + 2]) * factor).rounded()))))
            rgba[base + 3] = alpha
        }
        return try makeRGBAImage(rgba, width: width, height: height)
        #else
        throw ShapeEngineError.visionUnavailable("Vision framework is unavailable on this platform")
        #endif
    }

    /// Composite an RGBA `CGImage` onto a square pure-white RGB8 canvas (`size × size × 3`)
    /// matching `PaintEngine`'s `referenceRGB` contract.
    public static func compositeOnWhite(_ image: CGImage, size: Int = 512) throws -> [UInt8] {
        guard (2...2048).contains(size) else {
            throw ShapeEngineError.invalidInput("compositeOnWhite size must be in 2...2048, got \(size)")
        }
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw ShapeEngineError.runtimeFailure("Could not create sRGB color space")
        }
        var rgba = [UInt8](repeating: 255, count: size * size * 4)
        try rgba.withUnsafeMutableBytes { ptr in
            let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
            guard let ctx = CGContext(
                data: ptr.baseAddress,
                width: size,
                height: size,
                bitsPerComponent: 8,
                bytesPerRow: size * 4,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else {
                throw ShapeEngineError.runtimeFailure("Could not allocate white-composite context")
            }
            ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: size, height: size))
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: size, height: size))
        }
        var rgb = [UInt8]()
        rgb.reserveCapacity(size * size * 3)
        for i in stride(from: 0, to: rgba.count, by: 4) {
            rgb.append(rgba[i])
            rgb.append(rgba[i + 1])
            rgb.append(rgba[i + 2])
        }
        return rgb
    }

    private static func renderRGBA8(_ image: CGImage) throws -> [UInt8] {
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw ShapeEngineError.runtimeFailure("Could not create sRGB color space")
        }
        let width = image.width, height = image.height
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        try rgba.withUnsafeMutableBytes { ptr in
            let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
            guard let ctx = CGContext(
                data: ptr.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else {
                throw ShapeEngineError.runtimeFailure("Could not allocate RGBA bitmap context")
            }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        return rgba
    }

    private static func makeRGBAImage(_ rgba: [UInt8], width: Int, height: Int) throws -> CGImage {
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw ShapeEngineError.runtimeFailure("Could not create sRGB color space")
        }
        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw ShapeEngineError.runtimeFailure("Could not create CGDataProvider")
        }
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
        guard let result = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo),
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        ) else {
            throw ShapeEngineError.runtimeFailure("Could not construct output RGBA CGImage")
        }
        return result
    }

    private static func copyMaskAlpha8(
        _ buffer: CVPixelBuffer,
        expectedWidth: Int,
        expectedHeight: Int
    ) throws -> [UInt8] {
        let lockStatus = CVPixelBufferLockBaseAddress(buffer, .readOnly)
        guard lockStatus == kCVReturnSuccess else {
            throw ShapeEngineError.runtimeFailure("CVPixelBufferLockBaseAddress failed: \(lockStatus)")
        }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        let format = CVPixelBufferGetPixelFormatType(buffer)
        guard width > 0, height > 0, let baseAddress = CVPixelBufferGetBaseAddress(buffer) else {
            throw ShapeEngineError.runtimeFailure("Invalid Vision mask pixel buffer")
        }

        var sourceMask = [UInt8](repeating: 0, count: width * height)
        if format == kCVPixelFormatType_OneComponent32Float {
            guard bytesPerRow >= width * MemoryLayout<Float>.size else {
                throw ShapeEngineError.runtimeFailure("Vision float32 mask stride smaller than width")
            }
            for y in 0 ..< height {
                let row = baseAddress.advanced(by: y * bytesPerRow)
                    .assumingMemoryBound(to: Float.self)
                let dst = y * width
                for x in 0 ..< width {
                    let v = row[x]
                    let clamped = v.isFinite ? min(1.0, max(0.0, v)) : 0.0
                    sourceMask[dst + x] = UInt8((clamped * 255.0).rounded())
                }
            }
        } else if format == kCVPixelFormatType_OneComponent8 {
            guard bytesPerRow >= width else {
                throw ShapeEngineError.runtimeFailure("Vision uint8 mask stride smaller than width")
            }
            for y in 0 ..< height {
                let row = baseAddress.advanced(by: y * bytesPerRow)
                    .assumingMemoryBound(to: UInt8.self)
                sourceMask.withUnsafeMutableBufferPointer { dst in
                    dst.baseAddress!.advanced(by: y * width).update(from: row, count: width)
                }
            }
        } else {
            throw ShapeEngineError.visionUnavailable("Unsupported Vision mask pixel format: \(format)")
        }

        if width == expectedWidth && height == expectedHeight {
            return sourceMask
        }

        // Bilinearly resample if Vision returned a different mask size than the source image.
        var out = [UInt8](repeating: 0, count: expectedWidth * expectedHeight)
        let scaleX = Float(width) / Float(expectedWidth)
        let scaleY = Float(height) / Float(expectedHeight)
        for y in 0 ..< expectedHeight {
            let fy = min(Float(height - 1), max(0, (Float(y) + 0.5) * scaleY - 0.5))
            let y0 = Int(fy)
            let y1 = min(height - 1, y0 + 1)
            let wy = fy - Float(y0)
            for x in 0 ..< expectedWidth {
                let fx = min(Float(width - 1), max(0, (Float(x) + 0.5) * scaleX - 0.5))
                let x0 = Int(fx)
                let x1 = min(width - 1, x0 + 1)
                let wx = fx - Float(x0)
                let v00 = Float(sourceMask[y0 * width + x0])
                let v10 = Float(sourceMask[y0 * width + x1])
                let v01 = Float(sourceMask[y1 * width + x0])
                let v11 = Float(sourceMask[y1 * width + x1])
                let top = v00 + (v10 - v00) * wx
                let bot = v01 + (v11 - v01) * wx
                let val = top + (bot - top) * wy
                out[y * expectedWidth + x] = UInt8(min(255, max(0, Int(val.rounded()))))
            }
        }
        return out
    }
}
