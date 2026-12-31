import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import simd

package enum PaintPBRExport {
    private struct Corner: Hashable {
        let position: Int
        let uv: Int
    }

    package static func writeGLB(vertices: [SIMD3<Float>], faces: [Int32], uv: [SIMD2<Float>],
                                uvIndices: [Int32], atlas: PaintTextureBaker.Atlas, to file: URL) throws {
        guard !faces.isEmpty, faces.count <= UInt32.max, faces.count.isMultiple(of: 3), faces.count == uvIndices.count,
              faces.allSatisfy({ $0 >= 0 && Int($0) < vertices.count }),
              uvIndices.allSatisfy({ $0 >= 0 && Int($0) < uv.count }),
              vertices.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
              uv.allSatisfy({ $0.x.isFinite && $0.y.isFinite }) else {
            throw RuntimeError.invalidInput("Invalid Paint export geometry")
        }
        guard (1...2048).contains(atlas.size), atlas.albedoRGB.count == atlas.size * atlas.size * 3,
              atlas.materialRGB.count == atlas.albedoRGB.count,
              (1...4096).contains(atlas.coverageSize),
              atlas.coverage.count == atlas.coverageSize * atlas.coverageSize,
              atlas.coverage.allSatisfy({ $0 == 0 || $0 == 255 }) else {
            throw RuntimeError.invalidInput("Invalid Paint atlas size or coverage")
        }
        var packedMaterial = atlas.materialRGB
        for offset in stride(from: 0, to: packedMaterial.count, by: 3) {
            packedMaterial[offset + 2] = packedMaterial[offset]
            packedMaterial[offset] = 0
        }
        let albedo = try png(atlas.albedoRGB, size: atlas.size)
        let material = try png(packedMaterial, size: atlas.size)

        var corners: [Corner: UInt32] = [:]
        var ordered: [Corner] = []
        var indices: [UInt32] = []
        for (position, texture) in zip(faces, uvIndices) {
            let corner = Corner(position: Int(position), uv: Int(texture))
            if let index = corners[corner] {
                indices.append(index)
            } else {
                let index = UInt32(ordered.count)
                corners[corner] = index
                ordered.append(corner)
                indices.append(index)
            }
        }
        // Sum face normals on the source topology before duplicating vertices at UV cuts.
        var normals = [SIMD3<Float>](repeating: .zero, count: vertices.count)
        for face in stride(from: 0, to: faces.count, by: 3) {
            let a = Int(faces[face]), b = Int(faces[face + 1]), c = Int(faces[face + 2])
            let normal = simd_cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
            normals[a] += normal
            normals[b] += normal
            normals[c] += normal
        }

        var binary = Data()
        var views: [[String: Int]] = []
        var start = 0
        func finishView(target: Int? = nil) {
            var view = ["buffer": 0, "byteOffset": start, "byteLength": binary.count - start]
            view["target"] = target
            views.append(view)
            while binary.count % 4 != 0 { binary.append(0) }
            start = binary.count
        }
        func append(_ value: SIMD3<Float>) {
            binary.appendWord(value.x.bitPattern)
            binary.appendWord(value.y.bitPattern)
            binary.appendWord(value.z.bitPattern)
        }
        var lower = vertices[ordered[0].position], upper = lower
        for corner in ordered {
            let value = vertices[corner.position]
            lower = simd_min(lower, value)
            upper = simd_max(upper, value)
            append(value)
        }
        finishView(target: 34962)
        for corner in ordered {
            let normal = normals[corner.position]
            let length = simd_length(normal)
            guard length.isFinite else { throw RuntimeError.invalidInput("Non-finite Paint normal") }
            append(length > 0 ? normal / length : SIMD3(0, 1, 0))
        }
        finishView(target: 34962)
        for corner in ordered {
            let value = uv[corner.uv]
            binary.appendWord(value.x.bitPattern)
            binary.appendWord((1 - value.y).bitPattern)
        }
        finishView(target: 34962)
        for index in indices { binary.appendWord(index) }
        finishView(target: 34963)
        binary.append(albedo)
        finishView()
        binary.append(material)
        finishView()

        let primitive: [String: Any] = [
            "attributes": ["POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2], "indices": 3, "material": 0, "mode": 4,
        ]
        let pbr: [String: Any] = [
            "baseColorTexture": ["index": 0], "metallicRoughnessTexture": ["index": 1],
            "metallicFactor": 1, "roughnessFactor": 1,
        ]
        try writeEmbeddedGLB(document: [
            "asset": ["version": "2.0", "generator": "Hunyuan3DKit"],
            "scene": 0, "scenes": [["nodes": [0]]], "nodes": [["mesh": 0]],
            "meshes": [["primitives": [primitive]]],
            "buffers": [["byteLength": binary.count]], "bufferViews": views,
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": ordered.count, "type": "VEC3",
                 "min": [lower.x, lower.y, lower.z], "max": [upper.x, upper.y, upper.z]],
                ["bufferView": 1, "componentType": 5126, "count": ordered.count, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5126, "count": ordered.count, "type": "VEC2"],
                ["bufferView": 3, "componentType": 5125, "count": indices.count, "type": "SCALAR"],
            ],
            "images": [["bufferView": 4, "mimeType": "image/png"], ["bufferView": 5, "mimeType": "image/png"]],
            "textures": [["source": 0], ["source": 1]],
            "materials": [["pbrMetallicRoughness": pbr]],
        ], binary: binary, to: file)
    }

    private static func png(_ rgb: [UInt8], size: Int) throws -> Data {
        let output = NSMutableData()
        guard let provider = CGDataProvider(data: Data(rgb) as CFData),
              let image = CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 24,
                                  bytesPerRow: size * 3, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let encoder = CGImageDestinationCreateWithData(output, UTType.png.identifier as CFString, 1, nil) else {
            throw RuntimeError.invalidInput("Cannot create Paint atlas PNG")
        }
        CGImageDestinationAddImage(encoder, image, nil)
        guard CGImageDestinationFinalize(encoder) else {
            throw RuntimeError.invalidInput("Cannot encode Paint atlas PNG")
        }
        return output as Data
    }
}
