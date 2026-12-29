import CoreGraphics
import Darwin
import Foundation
import Hunyuan3DKit
import ImageIO
import UniformTypeIdentifiers

public enum ShapeAlphaProfile: Int, Sendable {
    case baseline = 32
    case grid48Experiment = 48

    public var policy: String {
        switch self {
        case .baseline: "shape-only-alpha"
        case .grid48Experiment: "shape-only-alpha-grid48-experiment"
        }
    }
}

package struct ShapeAlphaRequest: Decodable {
    let steps: Int
    let resolution: Int
    let seed: UInt64

    static func readSettings(at url: URL, profile: ShapeAlphaProfile = .baseline) throws -> Self {
        let settings = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        guard settings.steps == 15, settings.resolution == profile.rawValue, settings.seed == 42 else {
            throw RuntimeError.invalidInput("Shape Alpha requires 15 steps, resolution \(profile.rawValue) and seed 42")
        }
        return settings
    }

    @discardableResult
    static func validateForeground(at url: URL) throws -> CGImage {
        guard let reader = CGImageSourceCreateWithURL(url as CFURL, nil),
              (CGImageSourceGetType(reader) as String?) == UTType.png.identifier,
              let image = CGImageSourceCreateImageAtIndex(reader, 0, nil),
              (2...4096).contains(image.width), (2...4096).contains(image.height) else {
            throw RuntimeError.invalidInput("Shape Alpha requires a decodable foreground PNG with dimensions 2…4096")
        }
        switch image.alphaInfo {
        case .first, .last, .premultipliedFirst, .premultipliedLast:
            return image
        default:
            throw RuntimeError.invalidInput("Shape Alpha foreground PNG requires an alpha channel")
        }
    }
}

package struct ShapeAlphaOutput {
    let directory: URL
    let runID: UUID

    static func create(under root: URL, runID: UUID) throws -> Self {
        let directory = root.appendingPathComponent(runID.uuidString, isDirectory: true)
        // Creating this directory reserves the run ID, including when multiple calls use the same root.
        guard mkdir(directory.path, 0o700) == 0 else { throw fileError() }
        return Self(directory: directory, runID: runID)
    }

    func publish(write: (URL) throws -> Void, beforeCommit: () throws -> Void) throws -> URL {
        let destination = directory.appendingPathComponent("shape.glb")
        let temporary = directory.appendingPathComponent(".\(UUID().uuidString).glb.partial")
        let files = FileManager.default
        defer { try? files.removeItem(at: temporary) }
        try write(temporary)
        try beforeCommit()
        guard renamex_np(temporary.path, destination.path, UInt32(RENAME_EXCL)) == 0 else {
            throw Self.fileError()
        }
        return destination
    }

    private static func fileError() -> POSIXError {
        POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
}
