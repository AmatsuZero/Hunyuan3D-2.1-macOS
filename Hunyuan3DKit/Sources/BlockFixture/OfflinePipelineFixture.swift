import Foundation
import Hunyuan3DKit
import Metal
import MLX

/// End-to-end staged offline fixture for Issue #25:
/// Foreground RGBA PNG + white-composited 512x512 RGB8 reference + Shape/Paint assets ->
/// persisted shape.glb -> UV unwrap (MIT xatlas) -> budget gate -> textured paint.glb.
public enum OfflinePipelineFixture {
    private struct Manifest: Decodable {
        let shape_conditioner: String
        let shape_dit: String
        let shape_vae: String
        let paint_assets_json: String
    }

    public static func run(
        foreground: URL,
        referenceRGBFile: URL,
        initialLatentsFile: URL,
        manifestURL: URL,
        outputDir: URL,
        shapeSteps: Int = 15,
        shapeResolution: Int = 32,
        shapeSeed: UInt64 = 42,
        stopBeforePaint: Bool = false,
        progress: @escaping (String) throws -> Void
    ) throws {
        let fm = FileManager.default
        guard !fm.fileExists(atPath: outputDir.path) else {
            throw RuntimeError.invalidInput("OfflinePipeline output directory must not already exist")
        }
        try fm.createDirectory(at: outputDir, withIntermediateDirectories: true)

        let base = manifestURL.deletingLastPathComponent()
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        func resolve(_ path: String) -> URL {
            URL(fileURLWithPath: path, relativeTo: base).standardizedFileURL
        }
        let shapeAssets = OfflinePipeline.ShapeAssets(
            conditioner: resolve(manifest.shape_conditioner),
            dit: resolve(manifest.shape_dit),
            vae: resolve(manifest.shape_vae)
        )
        let paintAssets = try PaintEngineFixture.models(at: resolve(manifest.paint_assets_json), assetRoot: nil)
        let referenceData = try Data(contentsOf: referenceRGBFile)
        guard referenceData.count == 512 * 512 * 3 else {
            throw RuntimeError.invalidInput("Expected 512x512 RGB8 reference file (\(512 * 512 * 3) bytes)")
        }
        let noise = try loadArrays(url: initialLatentsFile)
        guard noise.count == 1, let initial = noise["latent"] else {
            throw RuntimeError.invalidInput("Expected initial.safetensors with single 'latent' tensor")
        }
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw RuntimeError.missingRasterizer
        }

        let whiteURL = outputDir.appendingPathComponent("shape.glb")
        let texturedURL = outputDir.appendingPathComponent("paint.glb")
        let request = OfflinePipeline.Request(
            foregroundURL: foreground,
            referenceRGB: Array(referenceData),
            shapeAssets: shapeAssets,
            paintAssets: paintAssets,
            initialLatents: initial,
            shapeSteps: shapeSteps,
            shapeResolution: shapeResolution,
            shapeSeed: shapeSeed,
            paintPolicy: .quality,
            whiteModelGLBURL: whiteURL,
            texturedGLBURL: texturedURL
        )

        let outcome = try OfflinePipeline.run(
            device: device,
            request: request,
            canStartPaint: { !stopBeforePaint },
            progress: progress
        )
        let summary: [String: Any]
        switch outcome {
        case let .completed(whiteModelURL, texturedModelURL, chartCount, atlasWidth, atlasHeight):
            summary = [
                "status": "completed",
                "white_model": whiteModelURL.lastPathComponent,
                "textured_model": texturedModelURL.lastPathComponent,
                "uv_chart_count": chartCount,
                "uv_atlas_width": atlasWidth,
                "uv_atlas_height": atlasHeight,
                "shape_steps": shapeSteps,
                "shape_resolution": shapeResolution,
                "shape_seed": shapeSeed,
            ]
        case let .stoppedBeforePaint(whiteModelURL, reason):
            summary = [
                "status": "stopped_before_paint",
                "reason": reason,
                "white_model": whiteModelURL.lastPathComponent,
                "shape_steps": shapeSteps,
                "shape_resolution": shapeResolution,
                "shape_seed": shapeSeed,
            ]
        }
        let json = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
        try json.write(to: outputDir.appendingPathComponent("summary.json"), options: .atomic)
    }
}
