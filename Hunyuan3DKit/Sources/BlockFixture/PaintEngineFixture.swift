import Foundation
import Hunyuan3DKit
import Metal
import MLX

/// Independent Quality run from a UV mesh, RGBA foreground and initial noise.
public enum PaintEngineFixture {
    private static func models(at url: URL, assetRoot: URL?) throws -> PaintEngine.Assets {
        let paths = try JSONDecoder().decode([String: String].self, from: Data(contentsOf: url))
        func file(_ key: String) throws -> URL {
            guard let name = paths[key], !name.isEmpty else {
                throw RuntimeError.invalidInput("Missing Paint asset \(key)")
            }
            if assetRoot != nil, name.hasPrefix("/") || name.contains("\0") {
                throw RuntimeError.invalidInput("Expected a relative Paint asset path for \(key)")
            }
            var path = URL(fileURLWithPath: name, relativeTo: url.deletingLastPathComponent())
            if key.hasSuffix("_manifest") {
                guard path.lastPathComponent == "manifest.json",
                      try path.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false else {
                    throw RuntimeError.invalidInput("Expected a regular manifest.json for \(key)")
                }
            }
            if let assetRoot {
                path = path.resolvingSymlinksInPath()
                guard path.path.hasPrefix(assetRoot.resolvingSymlinksInPath().path + "/") else {
                    throw RuntimeError.invalidInput("Paint asset outside the permitted directory: \(key)")
                }
            } else {
                path = path.standardizedFileURL
            }
            guard try path.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                throw RuntimeError.invalidInput("Expected a Paint file for \(key)")
            }
            return path
        }
        let dino: PaintDINOCondition.Source
        if paths["dino_q8_manifest"] != nil {
            let manifest = try file("dino_q8_manifest")
            guard paths["dino"] == nil, paths["dino_config"] == nil else {
                throw RuntimeError.invalidInput("Expected a single DINO q8 manifest without dense DINO paths")
            }
            dino = .q8Bundle(manifest.deletingLastPathComponent())
        } else {
            dino = try .dense(weights: file("dino"), config: file("dino_config"))
        }
        let inner: PaintInnerUNet.Source
        if paths["inner_unet_q8_manifest"] != nil {
            guard paths["inner_unet"] == nil else {
                throw RuntimeError.invalidInput("Expected a single Inner UNet source")
            }
            inner = try .q8Bundle(file("inner_unet_q8_manifest").deletingLastPathComponent())
        } else {
            inner = try .dense(file("inner_unet"))
        }
        let reference: PaintReferenceUNet.Source
        if paths["reference_unet_fp16_manifest"] != nil {
            guard paths["reference_unet"] == nil else {
                throw RuntimeError.invalidInput("Expected a single Reference UNet source")
            }
            reference = try .fp16Bundle(file("reference_unet_fp16_manifest").deletingLastPathComponent())
        } else {
            reference = try .quality(file("reference_unet"))
        }
        return try PaintEngine.Assets(
            vae: file("vae"), vaeConfig: file("vae_config"), dino: dino,
            conditions: file("conditions"), referenceUNet: reference,
            innerUNet: inner, scheduler: file("scheduler"))
    }

    public static func run(input: URL, assets: URL, output: URL, assetRoot: URL? = nil,
                           balancedQ8: Bool = false,
                           captureTrajectory: Bool = false, progress: (String) throws -> Void) throws {
        let mesh = try PaintMeshFixture(input: input)
        guard mesh.cameras.elevations == PaintGeometry.cameras.map(\.elevation),
              mesh.cameras.azimuths == PaintGeometry.cameras.map(\.azimuth),
              mesh.cameras.bake_weights == PaintEngine.bakeWeights else {
            throw RuntimeError.invalidInput("Expected the six Quality cameras and bake weights")
        }
        let models = try models(at: assets, assetRoot: assetRoot)
        let noise = try loadArrays(url: input.appendingPathComponent("initial.safetensors"))
        guard noise.count == 1, let initial = noise["latent"] else {
            throw RuntimeError.invalidInput("Expected only the initial Paint latent")
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw RuntimeError.missingRasterizer }
        try PaintBakeFixture.withOutput(at: output) {
            func saveTrajectory(_ tensors: [String: MLXArray]) throws {
                try save(arrays: tensors, url: output.appendingPathComponent("trajectory.safetensors"))
            }
            let result = try PaintEngine.generate(
                device: device, assets: models, vertices: mesh.vertices, faces: mesh.faces, uv: mesh.uv,
                referenceRGB: PaintGeometryFixture.reference(input: input), initialLatents: initial,
                policy: balancedQ8 ? .balancedQ8 : .quality,
                snapshot: { tensors in
                    try save(arrays: tensors, url: output.appendingPathComponent("conditions.safetensors"))
                }, trajectory: captureTrajectory ? saveTrajectory : nil, progress: progress)
            try save(arrays: ["latent": result.finalLatents, "rgb": result.pixels],
                     url: output.appendingPathComponent("diffusion-output.safetensors"))
            try PaintBakeFixture.write(mesh: mesh, atlas: result.atlas, to: output)
            try progress("export_end")
        }
    }
}
