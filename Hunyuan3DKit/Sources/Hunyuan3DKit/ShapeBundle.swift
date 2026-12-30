import CryptoKit
import Darwin
import Foundation

/// The three offline payloads selected by the Shape Only runtime.
public struct ShapeBundle: Sendable {
    package enum DiT: Int, CaseIterable, Sendable {
        case q4 = 4
        case q8 = 8

        fileprivate var componentID: String { "shape-dit-q\(rawValue)-blocks-only" }
    }

    public let conditioner: URL
    public let dit: URL
    public let vae: URL
    public let manifestSHA256: String

    public static func validate(at directory: URL) throws -> ShapeBundle {
        try validate(at: directory, dit: .q8)
    }

    package static func validate(at directory: URL, dit: DiT) throws -> ShapeBundle {
        try ModelBundle.shape(at: directory, dit: dit)
    }
}

/// Shared Bundle v2 reader for the payloads selected by each runtime.
package enum ModelBundle {
    private static let conditionerID = "shape-conditioner-dinov2l-float16"
    private static let vaeID = "shape-vae-decoder-float16"
    private static let paintDINOID = "dino-giant-q8"
    private static let paintInnerID = "paint-inner-q8-transformers"
    private static let paintReferenceID = "paint-reference-lean-fp16"
    // Hash sorted UTF-8 rows of name, dtype and comma-separated dimensions,
    // with tab separators and LF endings.
    // Offsets and payload contents are validated independently.
    private static let alphaLayouts = [
        conditionerID: "c766d86cbfe2aae58c81a8266e44e3e411df8283d3b7fe6305201e00bb30092b",
        ShapeBundle.DiT.q4.componentID: "d88a971d9c4a0a776f71e9293e6ad411cf988cbf6e91b789bde96e7ab7301a9a",
        ShapeBundle.DiT.q8.componentID: "907e1802babceff34c4b0af193db4c8f6866a72189f931b34b05d7c3fd81bab8",
        vaeID: "927ab8e89c82e3bfce61f2c0be91d2e35aea05a1d18775f6e3a90aebd484c161",
        paintDINOID: "28f22482cdcaf96db8d035697e823d77f7edfe8b2301784a1b9c80da95148ec8",
        paintInnerID: "40ec5f53e1aebc07c30ac772a342418756b3301c5653b551bbea141d3e6428df",
        paintReferenceID: "dd5c55a02cf2108dc328b531f96047b13a5321f0cecc23e8f6ef0a820135d8bc",
    ]
    private static let documentLimit = 4 * 1024 * 1024
    private static let fileNameCharacters = CharacterSet(
        charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    )

    private struct Manifest: Decodable {
        struct Compatibility: Decodable {
            let required_formats: [String]
            let optional_quantization: String
        }

        let schema: String
        let version: Int
        let compatibility: Compatibility
        let components: [Component]
    }

    private struct Component: Decodable {
        struct Payload: Decodable {
            let file: String
            let bytes: Int
            let sha256: String
        }

        struct Source: Decodable {
            let file: String
            let bytes: Int
            let sha256: String
            let relative_path: String
        }

        struct Quantization: Decodable {
            let scheme: String
            let bits: Int
            let group_size: Int
            let packed_weight: String
            let module_paths: [String]
        }

        struct QuantizationValue: Decodable {
            let affine: Quantization?

            init(from decoder: Decoder) throws {
                let value = try decoder.singleValueContainer()
                affine = value.decodeNil() ? nil : try value.decode(Quantization.self)
            }
        }

        let id: String
        let payload: Payload
        let config: Payload?
        let source: Source
        let tensor_count: Int
        let tensor_layout: String
        let precision: String
        let quantization: QuantizationValue
    }

    private struct DINOConfiguration: Decodable {
        let hidden_size: Int
        let image_size: Int
        let patch_size: Int
        let num_hidden_layers: Int
        let num_attention_heads: Int
    }

    private struct Tensor: Decodable {
        let dtype: String
        let shape: [Int]
        let data_offsets: [Int]
    }

    private struct BundleError: LocalizedError {
        let description: String
        var errorDescription: String? { description }
    }

    private static func readManifest(in root: URL) throws -> (components: [String: Component], sha256: String) {
        let manifestURL = try file("manifest.json", in: root)
        guard manifestURL.lastPathComponent == "manifest.json" else {
            throw invalid("expected a regular manifest.json inside the bundle")
        }
        let manifestStream = try FileHandle(forReadingFrom: manifestURL)
        let bytes = try manifestStream.read(upToCount: documentLimit + 1) ?? Data()
        try manifestStream.close()
        guard bytes.count <= documentLimit else { throw invalid("manifest exceeds the size limit") }
        let manifest: Manifest
        do {
            manifest = try JSONDecoder().decode(Manifest.self, from: bytes)
        } catch {
            throw invalid("invalid manifest document: \(error)")
        }
        guard manifest.schema == "hunyuan3d.mobile.model-bundle", manifest.version == 2,
              manifest.compatibility.required_formats == ["safetensors"],
              manifest.compatibility.optional_quantization == "mlx-affine-v1" else {
            throw invalid("unsupported manifest contract")
        }

        var byID: [String: Component] = [:]
        for component in manifest.components {
            guard byID.updateValue(component, forKey: component.id) == nil else {
                throw invalid("duplicate component \(component.id)")
            }
        }

        return (byID, hexadecimal(SHA256.hash(data: bytes)))
    }

    fileprivate static func shape(at directory: URL, dit: ShapeBundle.DiT) throws -> ShapeBundle {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let manifest = try readManifest(in: root)
        var unsupportedLayouts: [String] = []
        func payload(_ id: String) throws -> URL {
            guard let component = manifest.components[id] else { throw invalid("missing component \(id)") }
            let result = try validatePayload(in: root, component: component)
            if result.layout != alphaLayouts[id] { unsupportedLayouts.append(id) }
            return result.url
        }

        let bundle = try ShapeBundle(
            conditioner: payload(conditionerID), dit: payload(dit.componentID), vae: payload(vaeID),
            manifestSHA256: manifest.sha256
        )
        guard unsupportedLayouts.isEmpty else {
            throw invalid("unsupported Shape Alpha tensor layout: \(unsupportedLayouts.joined(separator: ", "))")
        }
        return bundle
    }

    package static func paintDINOQ8(at directory: URL) throws -> (weights: URL, config: URL) {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let manifest = try readManifest(in: root)
        guard let component = manifest.components[paintDINOID] else {
            throw invalid("missing component \(paintDINOID)")
        }
        guard component.payload.file == "\(paintDINOID).safetensors",
              component.source.relative_path == "dinov2-giant/model.safetensors",
              component.source.file == "model.safetensors",
              let config = component.config, config.file == "dino-giant.config.json",
              (1...documentLimit).contains(config.bytes) else {
            throw invalid("invalid Paint DINOv2-Giant manifest entry")
        }
        let url = try file(config.file, in: root)
        let stream = try FileHandle(forReadingFrom: url)
        defer { try? stream.close() }
        let bytes = try stream.read(upToCount: config.bytes + 1) ?? Data()
        guard url.lastPathComponent == config.file, bytes.count == config.bytes,
              hexadecimal(SHA256.hash(data: bytes)) == config.sha256 else {
            throw invalid("Paint DINOv2-Giant config size or checksum mismatch")
        }
        let result = try validatePayload(in: root, component: component)
        guard result.url.lastPathComponent == component.payload.file, result.layout == alphaLayouts[paintDINOID] else {
            throw invalid("unsupported Paint DINOv2-Giant tensor layout")
        }
        return (result.url, url)
    }

    package static func paintInnerQ8(at directory: URL) throws -> URL {
        try paintUNet(at: directory, id: paintInnerID, source: "paint-inner-unet-fp16.safetensors", count: 2014)
    }

    package static func paintReferenceFP16(at directory: URL) throws -> URL {
        try paintUNet(at: directory, id: paintReferenceID, source: "paint-reference-unet-fp32.safetensors", count: 686)
    }

    private static func paintUNet(at directory: URL, id: String, source: String, count: Int) throws -> URL {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let manifest = try readManifest(in: root)
        guard let component = manifest.components[id],
              component.payload.file == "\(id).safetensors",
              component.source.relative_path == "mlx-bundles/paint/\(source)",
              component.source.file == source, component.config == nil, component.tensor_count == count else {
            throw invalid("invalid Paint UNet manifest entry: \(id)")
        }
        let result = try validatePayload(in: root, component: component)
        guard result.url.lastPathComponent == component.payload.file, result.layout == alphaLayouts[id] else {
            throw invalid("unsupported Paint UNet tensor layout: \(id)")
        }
        return result.url
    }

    private static func file(_ name: String, in root: URL) throws -> URL {
        guard !name.isEmpty, name != ".", name != "..",
              name.unicodeScalars.allSatisfy(fileNameCharacters.contains) else {
            throw invalid("expected a single file name: \(name)")
        }
        let resolved = root.appendingPathComponent(name).resolvingSymlinksInPath()
        guard resolved.deletingLastPathComponent().path == root.path,
              try resolved.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw invalid("expected a regular file inside the bundle: \(name)")
        }
        return resolved
    }

    private static func validatePayload(in root: URL, component: Component) throws -> (url: URL, layout: String) {
        let label = component.id
        guard component.precision == "float16", component.tensor_layout == "safetensors",
              component.payload.file.hasSuffix(".safetensors"), component.tensor_count > 0,
              component.source.bytes > 0, !component.source.file.isEmpty,
              !component.source.relative_path.isEmpty,
              component.source.sha256.range(of: "^[a-f0-9]{64}$", options: .regularExpression) != nil else {
            throw invalid("unexpected component layout: \(label)")
        }
        let url = try file(component.payload.file, in: root)
        let stream = try FileHandle(forReadingFrom: url)
        defer { try? stream.close() }

        let actualSize = try stream.seekToEnd()
        guard component.payload.bytes >= 8, actualSize == UInt64(component.payload.bytes) else {
            throw invalid("payload size mismatch: \(label)")
        }
        try stream.seek(toOffset: 0)
        let prefix = try stream.read(upToCount: 8) ?? Data()
        let headerSize = prefix.enumerated().reduce(UInt64(0)) { size, byte in
            size | (UInt64(byte.element) << (byte.offset * 8))
        }
        guard prefix.count == 8, headerSize > 0, headerSize <= UInt64(documentLimit),
              headerSize <= actualSize - 8 else {
            throw invalid("invalid SafeTensors header size: \(label)")
        }

        let header = try stream.read(upToCount: Int(headerSize)) ?? Data()
        guard header.count == headerSize,
              var records = try JSONSerialization.jsonObject(with: header) as? [String: Any],
              let metadata = records.removeValue(forKey: "__metadata__") as? [String: String],
              metadata["schema"] == "hunyuan3d.mobile.weights.v2", metadata["component"] == label,
              records.count == component.tensor_count else {
            throw invalid("unexpected SafeTensors metadata: \(label)")
        }
        let descriptors = try JSONSerialization.data(withJSONObject: records)
        let tensors = try JSONDecoder().decode([String: Tensor].self, from: descriptors)
        try validateLayout(tensors, byteCount: Int(actualSize - 8 - headerSize), component: component,
                           metadata: metadata)

        var hash = SHA256()
        hash.update(data: prefix)
        hash.update(data: header)
        var remaining = actualSize - 8 - headerSize
        // Foundation's per-read Data objects can remain live until the caller drains its autorelease pool.
        var buffer = [UInt8](repeating: 0, count: documentLimit)
        try buffer.withUnsafeMutableBytes { storage in
            while remaining > 0 {
                let count = Darwin.read(stream.fileDescriptor, storage.baseAddress,
                                        Int(min(remaining, UInt64(storage.count))))
                if count < 0, errno == EINTR { continue }
                guard count >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
                guard count > 0 else { throw invalid("truncated payload: \(label)") }
                hash.update(bufferPointer: UnsafeRawBufferPointer(rebasing: storage.prefix(count)))
                remaining -= UInt64(count)
            }
        }
        guard hexadecimal(hash.finalize()) == component.payload.sha256,
              try stream.seekToEnd() == actualSize else {
            throw invalid("payload checksum mismatch: \(label)")
        }
        return (url, layoutDigest(tensors))
    }

    private static func layoutDigest(_ tensors: [String: Tensor]) -> String {
        let rows = tensors.sorted(by: { $0.key < $1.key }).map { name, tensor in
            let dimensions = tensor.shape.map(String.init).joined(separator: ",")
            return "\(name)\t\(tensor.dtype)\t\(dimensions)\n"
        }
        return hexadecimal(SHA256.hash(data: Data(rows.joined().utf8)))
    }

    private static func validateLayout(_ tensors: [String: Tensor], byteCount: Int, component: Component,
                                       metadata: [String: String]) throws {
        let label = component.id
        var affineKeys = Set<String>()
        let paintDINO = label == paintDINOID
        let paintInner = label == paintInnerID
        if paintInner || label == paintReferenceID {
            let expected = paintInner ? "hy3d-inner-unet-mlx-v1" : "hy3d-reference-unet-mlx-v1"
            guard metadata["source_schema"] == expected,
                  metadata["layout"] == "conv2d=OHWI;linear=OI;norm=channels" else {
                throw invalid("unexpected Paint UNet metadata: \(label)")
            }
        }
        let dit = ShapeBundle.DiT.allCases.first(where: { $0.componentID == label })
        if let bits = (paintDINO || paintInner) ? 8 : dit?.rawValue {
            guard let quant = component.quantization.affine, quant.scheme == "affine", quant.bits == bits,
                  quant.group_size == 64, quant.packed_weight == "uint32",
                  !paintDINO || quant.module_paths.count == 240,
                  !paintInner || quant.module_paths.count == 480,
                  !quant.module_paths.isEmpty, Set(quant.module_paths).count == quant.module_paths.count else {
                let scope = paintInner ? "transformer-only" : (paintDINO ? "encoder-only" : "block-only")
                throw invalid("expected \(scope) affine q\(bits)/g64: \(label)")
            }
            let wordsPerGroup = quant.group_size / (32 / quant.bits)
            for module in quant.module_paths {
                let weight = "\(module).weight"
                let scales = "\(module).scales"
                let biases = "\(module).biases"
                let eligible: Bool
                switch label {
                case paintInnerID: eligible = module.contains(".attentions.") || module.hasPrefix("mid_attn.")
                case paintDINOID: eligible = module.hasPrefix("encoder.layer.")
                default: eligible = module.hasPrefix("blocks.") && !module.hasSuffix(".moe.gate")
                }
                guard eligible,
                      let packed = tensors[weight], packed.dtype == "U32", packed.shape.count == 2,
                      packed.shape[1] > 0, packed.shape[1].isMultiple(of: wordsPerGroup),
                      let scale = tensors[scales], scale.dtype == "F16",
                      scale.shape == [packed.shape[0], packed.shape[1] / wordsPerGroup],
                      let bias = tensors[biases], bias.dtype == "F16", bias.shape == scale.shape else {
                    throw invalid("invalid packed Linear: \(module)")
                }
                affineKeys.formUnion([weight, scales, biases])
            }
        } else {
            guard component.quantization.affine == nil else { throw invalid("unexpected quantization: \(label)") }
        }
        if label == conditionerID {
            let positions = tensors["embeddings.position_embeddings"]
            let config = metadata["dinov2_config_json"].flatMap { text in
                try? JSONDecoder().decode(DINOConfiguration.self, from: Data(text.utf8))
            }
            guard positions?.dtype == "F32", positions?.shape == [1, 1370, 1024],
                  config?.hidden_size == 1024, config?.image_size == 518, config?.patch_size == 14,
                  config?.num_hidden_layers == 24, config?.num_attention_heads == 16 else {
                throw invalid("invalid Shape DINOv2 configuration or positions")
            }
        }

        var ranges: [Range<Int>] = []
        for (name, tensor) in tensors {
            let positionEmbedding = (label == conditionerID || paintDINO) && name == "embeddings.position_embeddings"
            let width = positionEmbedding || tensor.dtype == "U32" ? 4 : 2
            let dense = tensor.dtype == (positionEmbedding ? "F32" : "F16")
                && !name.hasSuffix(".scales") && !name.hasSuffix(".biases")
            guard affineKeys.contains(name) || dense,
                  !name.isEmpty, name.unicodeScalars.allSatisfy(fileNameCharacters.contains),
                  tensor.data_offsets.count == 2,
                  tensor.data_offsets[0] >= 0, tensor.data_offsets[0] <= tensor.data_offsets[1],
                  tensor.data_offsets[1] <= byteCount else {
                throw invalid("unexpected tensor layout: \(name)")
            }
            var bytes = width
            for dimension in tensor.shape {
                let (product, overflow) = bytes.multipliedReportingOverflow(by: dimension)
                guard dimension > 0, !overflow else { throw invalid("invalid tensor shape: \(name)") }
                bytes = product
            }
            let range = tensor.data_offsets[0]..<tensor.data_offsets[1]
            guard bytes == range.count else { throw invalid("invalid tensor byte count: \(name)") }
            ranges.append(range)
        }
        var cursor = 0
        for range in ranges.sorted(by: { $0.lowerBound < $1.lowerBound }) {
            guard range.lowerBound == cursor else { throw invalid("tensor offsets overlap or leave a gap") }
            cursor = range.upperBound
        }
        guard cursor == byteCount else { throw invalid("payload contains unindexed bytes") }
    }

    private static func hexadecimal(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }

    private static func invalid(_ description: String) -> BundleError {
        BundleError(description: description)
    }
}
