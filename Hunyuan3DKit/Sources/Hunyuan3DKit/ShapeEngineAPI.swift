import CoreGraphics
import Foundation
import ImageIO
import MLX
import simd

/// Typed error categories exposed by the public Phase 1 Shape API.
///
/// Designed to map cleanly across a versioned C ABI (`Embed Only` dynamic framework).
public enum ShapeEngineError: Error, Sendable, Equatable, CustomStringConvertible {
    case missingFile(String)
    case invalidBundle(String)
    case invalidInput(String)
    case visionUnavailable(String)
    case insufficientMemory(availableBytes: UInt64, requiredBytes: UInt64)
    case cancelled
    case busy
    case runtimeFailure(String)

    public var description: String {
        switch self {
        case let .missingFile(detail): return "missing_file: \(detail)"
        case let .invalidBundle(detail): return "invalid_bundle: \(detail)"
        case let .invalidInput(detail): return "invalid_input: \(detail)"
        case let .visionUnavailable(detail): return "vision_unavailable: \(detail)"
        case let .insufficientMemory(available, required):
            return "insufficient_memory: available=\(available) required=\(required)"
        case .cancelled: return "cancelled"
        case .busy: return "busy: another Shape/Paint generation is already running"
        case let .runtimeFailure(detail): return "runtime_failure: \(detail)"
        }
    }
}

/// Public mesh verification summary produced after Shape surface extraction.
public struct ShapeMeshStats: Sendable, Equatable {
    public let vertexCount: Int
    public let faceCount: Int
    public let isWatertight: Bool
    public let isWindingConsistent: Bool
    public let signedVolume: Double
    public let isFinite: Bool

    public init(
        vertexCount: Int,
        faceCount: Int,
        isWatertight: Bool,
        isWindingConsistent: Bool,
        signedVolume: Double,
        isFinite: Bool
    ) {
        self.vertexCount = vertexCount
        self.faceCount = faceCount
        self.isWatertight = isWatertight
        self.isWindingConsistent = isWindingConsistent
        self.signedVolume = signedVolume
        self.isFinite = isFinite
    }
}

/// High-level execution stages reported to host UI layers.
public enum ShapeStage: String, Sendable, Equatable {
    case segmenting
    case conditioning
    case denoising
    case decoding
    case extractingSurface = "extracting_surface"
    case completed
}

/// Structured progress payload emitted at safe cancellation boundaries.
public struct ShapeProgressEvent: Sendable, Equatable {
    public let stage: ShapeStage
    public let step: Int
    public let totalSteps: Int
    public let estimatedFootprintBytes: UInt64
    public let rawEvent: String

    public init(
        stage: ShapeStage,
        step: Int,
        totalSteps: Int,
        estimatedFootprintBytes: UInt64,
        rawEvent: String
    ) {
        self.stage = stage
        self.step = step
        self.totalSteps = totalSteps
        self.estimatedFootprintBytes = estimatedFootprintBytes
        self.rawEvent = rawEvent
    }
}

/// Default configuration for the public Phase 1 Shape Only API.
///
/// Defaults match the iPhone 16 Pro Max / iPhone Duo / iPad Air (M4) verified
/// compact MoE + q8 path.
public struct ShapeConfig: Sendable, Equatable {
    public var steps: Int
    public var resolution: Int
    public var seed: UInt64
    public var expertRows: ShapeExpertRows
    public var precision: ShapeBundle.DiT
    public var minAvailableMemoryBytes: UInt64

    public init(
        steps: Int = 15,
        resolution: Int = 32,
        seed: UInt64 = 42,
        expertRows: ShapeExpertRows = .compact,
        precision: ShapeBundle.DiT = .q8,
        minAvailableMemoryBytes: UInt64 = 512 * 1024 * 1024
    ) {
        self.steps = steps
        self.resolution = resolution
        self.seed = seed
        self.expertRows = expertRows
        self.precision = precision
        self.minAvailableMemoryBytes = minAvailableMemoryBytes
    }
}

/// Non-blocking single-task gate preventing concurrent MLX GPU generations inside one process.
final class ShapeEngineGate: @unchecked Sendable {
    static let shared = ShapeEngineGate()
    private let lock = NSLock()
    private var active = false

    func tryEnter() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !active else { return false }
        active = true
        return true
    }

    func leave() {
        lock.lock()
        defer { lock.unlock() }
        active = false
    }
}

extension ShapeSurface {
    /// Inspect mesh topology and return structured stats without mutating the surface.
    public func meshStats() -> ShapeMeshStats {
        let faceCount = indices.count / 3
        guard !points.isEmpty, !indices.isEmpty, indices.count.isMultiple(of: 3) else {
            return ShapeMeshStats(
                vertexCount: points.count,
                faceCount: faceCount,
                isWatertight: false,
                isWindingConsistent: false,
                signedVolume: 0,
                isFinite: false
            )
        }
        let finite = points.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
        guard finite else {
            return ShapeMeshStats(
                vertexCount: points.count,
                faceCount: faceCount,
                isWatertight: false,
                isWindingConsistent: false,
                signedVolume: 0,
                isFinite: false
            )
        }

        struct EdgeUse {
            var count = 0
            var orientation = 0
        }
        var edges: [UInt64: EdgeUse] = [:]
        edges.reserveCapacity(indices.count)
        var volumeTimesSix = 0.0
        var validIndices = true
        var noDegenerate = true

        for start in stride(from: 0, to: indices.count, by: 3) {
            let a = indices[start], b = indices[start + 1], c = indices[start + 2]
            guard Int(a) < points.count, Int(b) < points.count, Int(c) < points.count else {
                validIndices = false
                break
            }
            let p = SIMD3<Double>(points[Int(a)])
            let q = SIMD3<Double>(points[Int(b)])
            let r = SIMD3<Double>(points[Int(c)])
            if simd_length_squared(simd_cross(q - p, r - p)) <= 0 {
                noDegenerate = false
            }
            volumeTimesSix += simd_dot(p, simd_cross(q, r))
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let edge = (UInt64(min(u, v)) << 32) | UInt64(max(u, v))
                edges[edge, default: EdgeUse()].count += 1
                edges[edge, default: EdgeUse()].orientation += u < v ? 1 : -1
            }
        }

        let isWatertight = validIndices && noDegenerate && edges.values.allSatisfy { $0.count == 2 }
        let isWindingConsistent = validIndices && edges.values.allSatisfy { $0.count == 2 && $0.orientation == 0 }
        let signedVolume = (validIndices && volumeTimesSix.isFinite) ? (volumeTimesSix / 6.0) : 0
        return ShapeMeshStats(
            vertexCount: points.count,
            faceCount: faceCount,
            isWatertight: isWatertight,
            isWindingConsistent: isWindingConsistent,
            signedVolume: signedVolume,
            isFinite: validIndices && volumeTimesSix.isFinite
        )
    }

    /// Strict mesh validation throwing `ShapeEngineError.invalidInput` on open/degenerate/non-positive meshes.
    public func validate() throws -> ShapeMeshStats {
        do {
            try ShapeMeshValidation.validate(points: points, indices: indices)
        } catch {
            throw ShapeEngineError.invalidInput(String(describing: error))
        }
        return meshStats()
    }
}

extension ShapeOnly {
    /// Stable Phase 1 entry point accepting an image file URL and a validated `ShapeBundle`.
    ///
    /// Defaults to the verified compact MoE + q8 path with optional iOS 17+/macOS 14+ Vision
    /// foreground segmentation. Always clears MLX cache on completion, cancellation, or error.
    public static func generate(
        bundle: ShapeBundle,
        imageURL: URL,
        config: ShapeConfig = .init(),
        autoSegment: Bool = true,
        availableMemoryBytes: (() -> UInt64)? = nil,
        isCancelled: (() -> Bool)? = nil,
        progress: ((ShapeProgressEvent) -> Void)? = nil
    ) throws -> (surface: ShapeSurface, stats: ShapeMeshStats) {
        guard FileManager.default.fileExists(atPath: imageURL.path) else {
            throw ShapeEngineError.missingFile(imageURL.path)
        }
        guard let source = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw ShapeEngineError.invalidInput("Could not decode image at \(imageURL.lastPathComponent)")
        }
        return try generate(
            bundle: bundle,
            image: cgImage,
            config: config,
            autoSegment: autoSegment,
            availableMemoryBytes: availableMemoryBytes,
            isCancelled: isCancelled,
            progress: progress
        )
    }

    /// Stable Phase 1 entry point accepting a `CGImage` and a validated `ShapeBundle`.
    ///
    /// Enforces single-task execution per process, checks cancellation and memory budget at
    /// every safe boundary, and releases MLX cache via `defer { Memory.clearCache() }`.
    public static func generate(
        bundle: ShapeBundle,
        image: CGImage,
        config: ShapeConfig = .init(),
        autoSegment: Bool = true,
        availableMemoryBytes: (() -> UInt64)? = nil,
        isCancelled: (() -> Bool)? = nil,
        progress: ((ShapeProgressEvent) -> Void)? = nil
    ) throws -> (surface: ShapeSurface, stats: ShapeMeshStats) {
        guard ShapeEngineGate.shared.tryEnter() else {
            throw ShapeEngineError.busy
        }
        defer {
            Memory.clearCache()
            ShapeEngineGate.shared.leave()
        }

        func checkGuards() throws {
            if isCancelled?() == true {
                throw ShapeEngineError.cancelled
            }
            if let available = availableMemoryBytes?(), available < config.minAvailableMemoryBytes {
                throw ShapeEngineError.insufficientMemory(
                    availableBytes: available,
                    requiredBytes: config.minAvailableMemoryBytes
                )
            }
        }

        guard (1...100).contains(config.steps) else {
            throw ShapeEngineError.invalidInput("steps must be in 1...100, got \(config.steps)")
        }
        guard (16...80).contains(config.resolution) else {
            throw ShapeEngineError.invalidInput("resolution must be in 16...80, got \(config.resolution)")
        }
        for fileURL in [bundle.conditioner, bundle.dit, bundle.vae] {
            guard FileManager.default.fileExists(atPath: fileURL.path) else {
                throw ShapeEngineError.missingFile(fileURL.path)
            }
        }

        try checkGuards()

        let foregroundImage: CGImage
        if autoSegment {
            progress?(ShapeProgressEvent(
                stage: .segmenting,
                step: 0,
                totalSteps: 1,
                estimatedFootprintBytes: 0,
                rawEvent: "segment_start"
            ))
            foregroundImage = try ForegroundSegmenter.segment(image: image)
            progress?(ShapeProgressEvent(
                stage: .segmenting,
                step: 1,
                totalSteps: 1,
                estimatedFootprintBytes: UInt64(Memory.activeMemory),
                rawEvent: "segment_end"
            ))
        } else {
            foregroundImage = image
        }

        try checkGuards()

        let totalVolumeChunks = (config.resolution + 1) * (config.resolution + 1) * (config.resolution + 1)
        let surface: ShapeSurface
        do {
            surface = try generate(
                foreground: foregroundImage,
                conditioner: bundle.conditioner,
                dit: bundle.dit,
                vae: bundle.vae,
                steps: config.steps,
                resolution: config.resolution,
                seed: config.seed,
                expertRows: config.expertRows,
                precision: config.precision
            ) { raw in
                try checkGuards()
                let event = Self.mapProgressEvent(
                    raw,
                    totalSteps: config.steps,
                    totalVolumePoints: totalVolumeChunks
                )
                progress?(event)
            }
        } catch let error as ShapeEngineError {
            throw error
        } catch {
            throw ShapeEngineError.runtimeFailure(String(describing: error))
        }

        let stats = surface.meshStats()
        progress?(ShapeProgressEvent(
            stage: .completed,
            step: 1,
            totalSteps: 1,
            estimatedFootprintBytes: UInt64(Memory.activeMemory),
            rawEvent: "completed"
        ))
        return (surface, stats)
    }

    private static func mapProgressEvent(
        _ raw: String,
        totalSteps: Int,
        totalVolumePoints: Int
    ) -> ShapeProgressEvent {
        let active = UInt64(Memory.activeMemory)
        if raw == "conditioning_start" {
            return ShapeProgressEvent(stage: .conditioning, step: 0, totalSteps: 1,
                                      estimatedFootprintBytes: active, rawEvent: raw)
        }
        if raw == "conditioning_done" {
            return ShapeProgressEvent(stage: .conditioning, step: 1, totalSteps: 1,
                                      estimatedFootprintBytes: active, rawEvent: raw)
        }
        if raw.hasPrefix("dit_") {
            let parts = raw.split(separator: "_")
            let step = parts.count >= 2 ? (Int(parts[1]) ?? 0) : 0
            return ShapeProgressEvent(stage: .denoising, step: step, totalSteps: totalSteps,
                                      estimatedFootprintBytes: active, rawEvent: raw)
        }
        if raw == "denoise_done" {
            return ShapeProgressEvent(stage: .denoising, step: totalSteps, totalSteps: totalSteps,
                                      estimatedFootprintBytes: active, rawEvent: raw)
        }
        if raw == "vae_start" {
            return ShapeProgressEvent(stage: .decoding, step: 0, totalSteps: totalVolumePoints,
                                      estimatedFootprintBytes: active, rawEvent: raw)
        }
        if raw.hasPrefix("volume_") {
            let parts = raw.split(separator: "_")
            let done = parts.count >= 2 ? (Int(parts[1]) ?? 0) : 0
            let total = parts.count >= 3 ? (Int(parts[2]) ?? totalVolumePoints) : totalVolumePoints
            return ShapeProgressEvent(stage: .decoding, step: done, totalSteps: total,
                                      estimatedFootprintBytes: active, rawEvent: raw)
        }
        if raw == "surface" {
            return ShapeProgressEvent(stage: .extractingSurface, step: 0, totalSteps: 1,
                                      estimatedFootprintBytes: active, rawEvent: raw)
        }
        return ShapeProgressEvent(stage: .decoding, step: 0, totalSteps: 1,
                                  estimatedFootprintBytes: active, rawEvent: raw)
    }
}
