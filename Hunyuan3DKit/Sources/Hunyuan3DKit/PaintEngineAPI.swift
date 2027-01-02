import Darwin
import Foundation

/// Validated directory layout for the dense Quality Paint model payloads (~9.65 GB).
public struct PaintBundle: Sendable {
    public let vae: URL
    public let vaeConfig: URL
    public let dino: URL
    public let dinoConfig: URL
    public let conditions: URL
    public let referenceUNet: URL
    public let innerUNet: URL
    public let scheduler: URL

    /// Validate that all 8 required dense Paint files exist as non-symlink, non-empty regular files.
    public static func validate(at directory: URL) throws -> PaintBundle {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        func requireFile(_ name: String) throws -> URL {
            let candidate = root.appendingPathComponent(name)
            var statBuf = stat()
            guard lstat(candidate.path, &statBuf) == 0 else {
                throw ShapeEngineError.missingFile(candidate.path)
            }
            guard (statBuf.st_mode & S_IFMT) == S_IFREG else {
                throw ShapeEngineError.invalidBundle("Expected regular non-symlink file: \(name)")
            }
            guard statBuf.st_size > 0 else {
                throw ShapeEngineError.invalidBundle("Empty Paint payload file: \(name)")
            }
            return candidate
        }
        return try PaintBundle(
            vae: requireFile("vae.safetensors"),
            vaeConfig: requireFile("vae_config.json"),
            dino: requireFile("dino.safetensors"),
            dinoConfig: requireFile("dino_config.json"),
            conditions: requireFile("conditions.safetensors"),
            referenceUNet: requireFile("reference_unet.safetensors"),
            innerUNet: requireFile("inner_unet.safetensors"),
            scheduler: requireFile("scheduler.json")
        )
    }

    /// Construct standard Quality `PaintEngine.Assets` pointing at this validated dense bundle.
    public func makeAssets() -> PaintEngine.Assets {
        PaintEngine.Assets(
            vae: vae,
            vaeConfig: vaeConfig,
            dino: .dense(weights: dino, config: dinoConfig),
            conditions: conditions,
            referenceUNet: .quality(referenceUNet),
            innerUNet: .dense(innerUNet),
            scheduler: scheduler
        )
    }
}

extension PaintEngine.Assets {
    /// Convenience initializer for the default dense Quality `PaintBundle`.
    public init(bundle: PaintBundle) {
        self = bundle.makeAssets()
    }
}
