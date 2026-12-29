import CryptoKit
import Foundation
import Hunyuan3DKit

public enum ShapeAlphaFixture {
    private static let conditioner = "shape-conditioner-dinov2l-float16"
    private static let vae = "shape-vae-decoder-float16"

    private enum Fault: String, CaseIterable {
        case missing, duplicate, traversal, symlink, size, checksum, group, protectedProjection, sidecarDtype
        case missingSource, missingQuantization, conditionerConfig, positionShape, unsupportedArchitecture
        case wrongBits, packedWidth, packedGate
    }

    public static func checkBundles(in directory: URL) throws -> [String] {
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: false)
        var passed: [String] = []
        let packedChecks: [Fault] = [.group, .protectedProjection, .sidecarDtype, .wrongBits,
                                     .packedWidth, .packedGate, .unsupportedArchitecture]
        let checks = Fault.allCases.map { ($0, ShapeBundle.DiT.q8) } + packedChecks.map { ($0, .q4) }
        for (fault, precision) in checks {
            let name = precision == .q8 ? fault.rawValue : "q4-" + fault.rawValue
            let path = directory.appendingPathComponent(name)
            try writeBundle(at: path, fault: fault, bits: precision.rawValue)
            let expected: String
            switch fault {
            case .missing: expected = "missing component"
            case .duplicate: expected = "duplicate component"
            case .traversal: expected = "single file name"
            case .symlink: expected = "regular file inside the bundle"
            case .size: expected = "payload size mismatch"
            case .checksum: expected = "payload checksum mismatch"
            case .missingSource, .missingQuantization: expected = "invalid manifest document"
            case .conditionerConfig, .positionShape: expected = "invalid Shape DINOv2 configuration or positions"
            case .group, .wrongBits: expected = "affine q\(precision.rawValue)/g64"
            case .protectedProjection, .sidecarDtype, .packedWidth, .packedGate: expected = "invalid packed Linear"
            case .unsupportedArchitecture: expected = "unsupported Shape Alpha tensor layout: \(conditioner)"
            }
            do {
                _ = try ShapeBundle.validate(at: path, dit: precision)
                throw fixtureError("accepted invalid fixture \(name)")
            } catch {
                guard error.localizedDescription.contains(expected) else { throw error }
            }
            passed.append(name)
        }
        return passed
    }

    private static func writeBundle(at directory: URL, fault: Fault, bits: Int) throws {
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: false)
        var components: [[String: Any]] = []
        let dit = "shape-dit-q\(bits)-blocks-only"
        let block: String
        switch fault {
        case .protectedProjection: block = "x_embedder"
        case .packedGate: block = "blocks.15.moe.gate"
        default: block = "blocks.0.attn1.to_q"
        }
        for id in [conditioner, dit, vae] {
            if fault == .missing, id == vae { continue }
            var metadata = ["schema": "hunyuan3d.mobile.weights.v2", "component": id]
            let tensors: [(String, String, [Int])]
            switch id {
            case conditioner:
                metadata["dinov2_config_json"] = fault == .conditionerConfig ? "{}" :
                    #"{"hidden_size":1024,"image_size":518,"patch_size":14,"num_hidden_layers":24,"num_attention_heads":16}"#
                tensors = [
                    ("embeddings.position_embeddings", "F32", fault == .positionShape ? [1, 1, 1] : [1, 1370, 1024]),
                    ("embeddings.patch_embeddings.projection.weight", "F16", [1]),
                ]
            case dit:
                tensors = [
                    ("\(block).weight", "U32", [1, fault == .packedWidth ? 15 : 2 * bits]),
                    ("\(block).scales", fault == .sidecarDtype ? "F32" : "F16", [1, 1]),
                    ("\(block).biases", "F16", [1, 1]),
                    ("final_layer.linear.weight", "F16", [1, 1]),
                ]
            default:
                tensors = [("post_kl.weight", "F16", [1, 1])]
            }

            var header: [String: Any] = ["__metadata__": metadata]
            var payloadBytes = 0
            for (name, dtype, shape) in tensors {
                let size = shape.reduce(dtype == "F16" ? 2 : 4, *)
                header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [payloadBytes, payloadBytes + size]]
                payloadBytes += size
            }
            let json = try JSONSerialization.data(withJSONObject: header, options: .sortedKeys)
            var length = UInt64(json.count).littleEndian
            var file = withUnsafeBytes(of: &length) { Data($0) }
            file.append(json)
            file.append(Data(count: payloadBytes))
            let name = "\(id).safetensors"
            let destination = directory.appendingPathComponent(name)
            if fault == .symlink, id == conditioner {
                let outside = directory.deletingLastPathComponent().appendingPathComponent("outside.safetensors")
                try file.write(to: outside, options: .withoutOverwriting)
                try manager.createSymbolicLink(at: destination, withDestinationURL: outside)
            } else {
                try file.write(to: destination, options: .withoutOverwriting)
            }

            let receipt: [String: Any] = [
                "file": fault == .traversal && id == conditioner ? "../\(name)" : name,
                "bytes": file.count + (fault == .size && id == conditioner ? 1 : 0),
                "sha256": fault == .checksum && id == conditioner ? String(repeating: "0", count: 64) : digest(file),
            ]
            let quantization: Any = id == dit ? [
                "scheme": "affine", "bits": fault == .wrongBits ? (bits == 4 ? 8 : 4) : bits,
                "group_size": fault == .group ? 32 : 64,
                "packed_weight": "uint32", "module_paths": [block],
            ] : NSNull()
            var component: [String: Any] = [
                "id": id, "payload": receipt, "tensor_count": tensors.count, "tensor_layout": "safetensors",
                "precision": "float16", "quantization": quantization,
                "source": ["file": name, "relative_path": "mlx-bundles/shape/" + name,
                           "bytes": file.count, "sha256": digest(file)],
            ]
            if id == conditioner, fault == .missingSource { component.removeValue(forKey: "source") }
            if id == conditioner, fault == .missingQuantization { component.removeValue(forKey: "quantization") }
            components.append(component)
        }
        if fault == .duplicate { components.append(components[0]) }
        let manifest: [String: Any] = [
            "schema": "hunyuan3d.mobile.model-bundle", "version": 2,
            "compatibility": ["required_formats": ["safetensors"], "optional_quantization": "mlx-affine-v1"],
            "components": components,
        ]
        let data = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: directory.appendingPathComponent("manifest.json"), options: .withoutOverwriting)
    }

    private static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func fixtureError(_ message: String) -> NSError {
        NSError(domain: "ShapeAlphaFixture", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
    }
}
