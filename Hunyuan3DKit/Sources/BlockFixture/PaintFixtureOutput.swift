import Foundation
import Hunyuan3DKit
import MLX

struct PaintFixtureOutput {
    private let url: URL

    init(_ url: URL) throws {
        let manager = FileManager.default
        guard url.pathExtension == "safetensors", !manager.fileExists(atPath: url.path),
              (try? manager.destinationOfSymbolicLink(atPath: url.path)) == nil else {
            throw RuntimeError.invalidInput("Expected a new Paint safetensors output")
        }
        self.url = url
    }

    func publish(_ arrays: [String: MLXArray], metadata: [String: String] = [:]) throws {
        let manager = FileManager.default
        let temporary = url.deletingLastPathComponent().appendingPathComponent("\(UUID()).safetensors")
        defer { try? manager.removeItem(at: temporary) }
        try save(arrays: arrays, metadata: metadata, url: temporary)
        // Fail if another writer claimed the destination during inference.
        try manager.linkItem(at: temporary, to: url)
    }
}
