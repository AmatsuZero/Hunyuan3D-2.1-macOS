import Foundation
import Metal
import MLX

/// Staged offline orchestration for Issue #25:
/// Foreground -> ShapeOnly -> persist white-model GLB -> release Shape ->
/// MIT xatlas UV unwrap -> budget gate -> PaintEngine -> PBR GLB export.
package enum OfflinePipeline {
    package struct ShapeAssets {
        let conditioner: URL
        let dit: URL
        let vae: URL

        package init(conditioner: URL, dit: URL, vae: URL) {
            self.conditioner = conditioner
            self.dit = dit
            self.vae = vae
        }
    }

    package struct Request {
        let foregroundURL: URL
        let referenceRGB: [UInt8]
        let shapeAssets: ShapeAssets
        let paintAssets: PaintEngine.Assets
        let initialLatents: MLXArray
        let shapeSteps: Int
        let shapeResolution: Int
        let shapeSeed: UInt64
        let paintPolicy: PaintEngine.ExecutionPolicy
        let whiteModelGLBURL: URL
        let texturedGLBURL: URL

        package init(
            foregroundURL: URL,
            referenceRGB: [UInt8],
            shapeAssets: ShapeAssets,
            paintAssets: PaintEngine.Assets,
            initialLatents: MLXArray,
            shapeSteps: Int = 15,
            shapeResolution: Int = 32,
            shapeSeed: UInt64 = 42,
            paintPolicy: PaintEngine.ExecutionPolicy = .quality,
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
            self.whiteModelGLBURL = whiteModelGLBURL
            self.texturedGLBURL = texturedGLBURL
        }
    }

    package enum Outcome {
        case completed(whiteModelURL: URL, texturedModelURL: URL, chartCount: Int, atlasWidth: Int, atlasHeight: Int)
        case stoppedBeforePaint(whiteModelURL: URL, reason: String)
    }

    /// Runs the full staged pipeline. The white-model GLB is always persisted
    /// and MLX cache cleared before UV unwrap or Paint allocation begins.
    package static func run(
        device: any MTLDevice,
        request: Request,
        canStartPaint: () throws -> Bool = { true },
        progress: @escaping (String) throws -> Void
    ) throws -> Outcome {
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
        let rawVertices = surface.points
        let rawIndices = surface.indices
        Memory.clearCache()
        try progress("shape_released")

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
}
