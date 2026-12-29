/// Straight-alpha foreground compositing and bicubic RGB resizing for Paint.
/// RGB8 is quantized after each resize axis, matching the Python conditioning path.
package enum PaintConditionPixels {
    package static func compositeOnWhite(_ rgba: [UInt8]) throws -> [UInt8] {
        guard !rgba.isEmpty, rgba.count.isMultiple(of: 4) else {
            throw RuntimeError.invalidInput("Invalid Paint foreground RGBA")
        }
        var rgb = [UInt8](repeating: 0, count: rgba.count / 4 * 3)
        for pixel in 0..<(rgba.count / 4) {
            let alpha = Int(rgba[4 * pixel + 3])
            let white = 255 * (255 - alpha)
            for channel in 0..<3 {
                rgb[3 * pixel + channel] = UInt8((Int(rgba[4 * pixel + channel]) * alpha + white + 127) / 255)
            }
        }
        return rgb
    }

    package static func resizeRGB(_ rgb: [UInt8], width: Int, height: Int, outputSize: Int) throws -> [UInt8] {
        guard (1...4096).contains(width), (1...4096).contains(height), (1...4096).contains(outputSize),
              rgb.count == width * height * 3 else {
            throw RuntimeError.invalidInput("Invalid Paint RGB dimensions")
        }
        let horizontal = width == outputSize ? rgb : resample(rgb, width: width, height: height,
                                                               length: outputSize, alongRows: true)
        return height == outputSize ? horizontal : resample(horizontal, width: outputSize, height: height,
                                                            length: outputSize, alongRows: false)
    }

    private static func resample(_ pixels: [UInt8], width: Int, height: Int, length: Int,
                                 alongRows: Bool) -> [UInt8] {
        let inputLength = alongRows ? width : height
        let otherLength = alongRows ? height : width
        let inputStride = alongRows ? 3 : width * 3
        let inputLineStride = alongRows ? width * 3 : 3
        let outputLineStride = alongRows ? length * 3 : 3
        let scale = Double(inputLength) / Double(length)
        let support = max(1, scale)
        let unity = 1 << 22
        let taps = (0..<length).map { index in
            let center = (Double(index) + 0.5) * scale
            let start = max(0, Int(center - 2 * support + 0.5))
            let end = min(inputLength, Int(center + 2 * support + 0.5))
            let weights = (start..<end).map { source in
                cubic(abs((Double(source) + 0.5 - center) / support))
            }
            let total = weights.reduce(0, +)
            return (start, weights.map { Int(($0 / total * Double(unity)).rounded()) })
        }
        var output = [UInt8](repeating: 0, count: length * otherLength * 3)
        for line in 0..<otherLength {
            for (index, tap) in taps.enumerated() {
                let base = line * inputLineStride + tap.0 * inputStride
                var channels = SIMD3<Int>(repeating: unity / 2)
                for (offset, weight) in tap.1.enumerated() {
                    let source = base + offset * inputStride
                    channels &+= SIMD3(Int(pixels[source]), Int(pixels[source + 1]), Int(pixels[source + 2])) &* weight
                }
                let destination = line * outputLineStride + index * inputStride
                for channel in 0..<3 {
                    output[destination + channel] = UInt8(clamping: channels[channel] >> 22)
                }
            }
        }
        return output
    }

    private static func cubic(_ distance: Double) -> Double {
        switch distance {
        case ..<1: return 1 + distance * distance * (1.5 * distance - 2.5)
        case ..<2: return -0.5 * (distance - 1) * (distance - 2) * (distance - 2)
        default: return 0
        }
    }
}
