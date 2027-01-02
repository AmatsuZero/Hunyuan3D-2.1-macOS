import CoreGraphics
import Foundation
import Metal
import MLX

/// Staged offline orchestration for Issue #25:
/// Foreground -> ShapeOnly -> persist white-model GLB -> release Shape ->
/// MIT xatlas UV unwrap -> budget gate -> PaintEngine -> PBR GLB export.
public enum OfflinePipeline {
    public struct ShapeAssets: Sendable {
        public let conditioner: URL
        public let dit: URL
        public let vae: URL

        public init(conditioner: URL, dit: URL, vae: URL) {
            self.conditioner = conditioner
            self.dit = dit
            self.vae = vae
        }
    }

    public struct Request {
        public let foregroundURL: URL
        public let referenceRGB: [UInt8]
        public let shapeAssets: ShapeAssets
        public let paintAssets: PaintEngine.Assets
        public let initialLatents: MLXArray
        public let shapeSteps: Int
        public let shapeResolution: Int
        public let shapeSeed: UInt64
        public let paintPolicy: PaintEngine.ExecutionPolicy
        public let targetFaceCount: Int?
        public let whiteModelGLBURL: URL
        public let texturedGLBURL: URL

        public init(
            foregroundURL: URL,
            referenceRGB: [UInt8],
            shapeAssets: ShapeAssets,
            paintAssets: PaintEngine.Assets,
            initialLatents: MLXArray,
            shapeSteps: Int = 15,
            shapeResolution: Int = 32,
            shapeSeed: UInt64 = 42,
            paintPolicy: PaintEngine.ExecutionPolicy = .quality,
            targetFaceCount: Int? = nil,
            whiteModelGLBURL: URL,
            texturedGLBURL: URL
        ) {
            self.foregroundURL = foregroundURL
            self.referenceRGB = referenceRGB
            self.shapeAssets = shapeAssets
            self.paintAssets = paintAssets
            self.initialLatents = initialLatents
            self.shapeSteps = shapeSteps
            self.shapeResolution = shapeResolution
            self.shapeSeed = shapeSeed
            self.paintPolicy = paintPolicy
            self.targetFaceCount = targetFaceCount
            self.whiteModelGLBURL = whiteModelGLBURL
            self.texturedGLBURL = texturedGLBURL
        }
    }

    public enum Outcome: Sendable {
        case completed(whiteModelURL: URL, texturedModelURL: URL, chartCount: Int, atlasWidth: Int, atlasHeight: Int)
        case stoppedBeforePaint(whiteModelURL: URL, reason: String)
    }

    /// Runs the full staged pipeline. The white-model GLB is always persisted
    /// and MLX cache cleared before mesh simplification, UV unwrap, or Paint allocation begins.
    public static func run(
        device: any MTLDevice,
        request: Request,
        canStartPaint: () throws -> Bool = { true },
        progress: @escaping (String) throws -> Void
    ) throws -> Outcome {
        guard ShapeEngineGate.shared.tryEnter() else {
            throw ShapeEngineError.busy
        }
        defer {
            Memory.clearCache()
            ShapeEngineGate.shared.leave()
        }

        try progress("shape_start")
        let surface = try ShapeOnly.generate(
            foreground: request.foregroundURL,
            conditioner: request.shapeAssets.conditioner,
            dit: request.shapeAssets.dit,
            vae: request.shapeAssets.vae,
            steps: request.shapeSteps,
            resolution: request.shapeResolution,
            seed: request.shapeSeed,
            progress: progress
        )
        try surface.writeGLB(to: request.whiteModelGLBURL)
        try progress("shape_persisted")
        var rawVertices = surface.points
        var rawIndices = surface.indices
        Memory.clearCache()
        try progress("shape_released")

        if let targetFaces = request.targetFaceCount, targetFaces > 0, targetFaces < rawIndices.count / 3 {
            try progress("mesh_simplify_start")
            let simplified = try PaintMeshSimplify.simplify(
                vertices: rawVertices,
                indices: rawIndices,
                targetFaceCount: targetFaces
            )
            rawVertices = simplified.vertices
            rawIndices = simplified.indices
            try progress("mesh_simplify_end")
        }

        try progress("uv_unwrap_start")
        let unwrapped = try PaintUVUnwrap.unwrap(vertices: rawVertices, faces: rawIndices)
        try progress("uv_unwrap_end")

        let allowPaint = try canStartPaint()
        try progress("paint_budget_checked")
        guard allowPaint else {
            Memory.clearCache()
            return .stoppedBeforePaint(
                whiteModelURL: request.whiteModelGLBURL,
                reason: "insufficient_budget_before_paint"
            )
        }

        try progress("paint_start")
        let output = try PaintEngine.generate(
            device: device,
            assets: request.paintAssets,
            vertices: unwrapped.vertices,
            faces: unwrapped.faces,
            uv: unwrapped.uv,
            referenceRGB: request.referenceRGB,
            initialLatents: request.initialLatents,
            policy: request.paintPolicy,
            progress: progress
        )
        try progress("paint_end")

        try progress("pbr_export_start")
        try PaintPBRExport.writeGLB(
            vertices: unwrapped.vertices,
            faces: unwrapped.faces,
            uv: unwrapped.uv,
            uvIndices: unwrapped.faces,
            atlas: output.atlas,
            to: request.texturedGLBURL
        )
        Memory.clearCache()
        try progress("pbr_export_end")
        try progress("offline_pipeline_complete")
        return .completed(
            whiteModelURL: request.whiteModelGLBURL,
            texturedModelURL: request.texturedGLBURL,
            chartCount: unwrapped.chartCount,
            atlasWidth: unwrapped.atlasWidth,
            atlasHeight: unwrapped.atlasHeight
        )
    }

    /// Bundle-first overload defaulting to the verified `compact` MoE + `q8` Shape path,
    /// optional iOS 17+ `Vision` foreground segmentation, and automatic `512×512`
    /// white-background compositing for `PaintEngine`.
    ///
    /// Designed for `ondevice-ai-kit` / 8 GB+ devices so end-to-end Shape → Paint shares
    /// the same `ShapeConfig` defaults as Phase 1 `ShapeOnly.generate(bundle:...)`.
    public static func run(
        device: any MTLDevice,
        shapeBundle: ShapeBundle,
        image: CGImage,
        shapeConfig: ShapeConfig = .init(),
        autoSegment: Bool = true,
        paintBundle: PaintBundle,
        paintPolicy: PaintEngine.ExecutionPolicy = .quality,
        targetFaceCount: Int? = nil,
        whiteModelGLBURL: URL,
        texturedGLBURL: URL,
        initialLatents: MLXArray? = nil,
        availableMemoryBytes: (() -> UInt64)? = nil,
        isCancelled: (() -> Bool)? = nil,
        canStartPaint: () throws -> Bool = { true },
        progress: @escaping (String) throws -> Void
    ) throws -> Outcome {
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
            if let available = availableMemoryBytes?(), available < shapeConfig.minAvailableMemoryBytes {
                throw ShapeEngineError.insufficientMemory(
                    availableBytes: available,
                    requiredBytes: shapeConfig.minAvailableMemoryBytes
                )
            }
        }

        guard (1...100).contains(shapeConfig.steps) else {
            throw ShapeEngineError.invalidInput("steps must be in 1...100, got \(shapeConfig.steps)")
        }
        guard (16...80).contains(shapeConfig.resolution) else {
            throw ShapeEngineError.invalidInput("resolution must be in 16...80, got \(shapeConfig.resolution)")
        }

        try checkGuards()
        let foreground: CGImage
        if autoSegment {
            try progress("segment_start")
            foreground = try ForegroundSegmenter.segment(image: image)
            try progress("segment_end")
        } else {
            foreground = image
        }
        try checkGuards()

        try progress("shape_start")
        let surface = try ShapeOnly.generate(
            foreground: foreground,
            conditioner: shapeBundle.conditioner,
            dit: shapeBundle.dit,
            vae: shapeBundle.vae,
            steps: shapeConfig.steps,
            resolution: shapeConfig.resolution,
            seed: shapeConfig.seed,
            expertRows: shapeConfig.expertRows,
            precision: shapeConfig.precision
        ) { raw in
            try checkGuards()
            try progress(raw)
        }
        try surface.writeGLB(to: whiteModelGLBURL)
        try progress("shape_persisted")
        var rawVertices = surface.points
        var rawIndices = surface.indices
        Memory.clearCache()
        try progress("shape_released")
        try checkGuards()

        if let targetFaces = targetFaceCount, targetFaces > 0, targetFaces < rawIndices.count / 3 {
            try progress("mesh_simplify_start")
            let simplified = try PaintMeshSimplify.simplify(
                vertices: rawVertices,
                indices: rawIndices,
                targetFaceCount: targetFaces
            )
            rawVertices = simplified.vertices
            rawIndices = simplified.indices
            try progress("mesh_simplify_end")
        }

        try progress("uv_unwrap_start")
        let unwrapped = try PaintUVUnwrap.unwrap(vertices: rawVertices, faces: rawIndices)
        try progress("uv_unwrap_end")
        try checkGuards()

        let allowPaint = try canStartPaint()
        try progress("paint_budget_checked")
        guard allowPaint else {
            Memory.clearCache()
            return .stoppedBeforePaint(
                whiteModelURL: whiteModelGLBURL,
                reason: "insufficient_budget_before_paint"
            )
        }

        let referenceRGB = try ForegroundSegmenter.compositeOnWhite(foreground, size: 512)
        let latents = initialLatents ?? MLXRandom.normal([12, 4, 64, 64]).asType(.float16)

        try progress("paint_start")
        let output = try PaintEngine.generate(
            device: device,
            assets: paintBundle.makeAssets(),
            vertices: unwrapped.vertices,
            faces: unwrapped.faces,
            uv: unwrapped.uv,
            referenceRGB: referenceRGB,
            initialLatents: latents,
            policy: paintPolicy
        ) { raw in
            try checkGuards()
            try progress(raw)
        }
        try progress("paint_end")

        try progress("pbr_export_start")
        try PaintPBRExport.writeGLB(
            vertices: unwrapped.vertices,
            faces: unwrapped.faces,
            uv: unwrapped.uv,
            uvIndices: unwrapped.faces,
            atlas: output.atlas,
            to: texturedGLBURL
        )
        Memory.clearCache()
        try progress("pbr_export_end")
        try progress("offline_pipeline_complete")
        return .completed(
            whiteModelURL: whiteModelGLBURL,
            texturedModelURL: texturedGLBURL,
            chartCount: unwrapped.chartCount,
            atlasWidth: unwrapped.atlasWidth,
            atlasHeight: unwrapped.atlasHeight
        )
    }
}
