import Metal
import NativeGeometry
import TextureProcessing
import simd

/// Projects paired Paint views onto a frozen, already-unwrapped triangle mesh.
public struct PaintTextureBaker {
    public struct ViewPair: Sendable {
        public let albedoRGB: [UInt8]
        public let materialRGB: [UInt8]
        public let elevation: Double
        public let azimuth: Double
        public let weight: Float

        public init(albedoRGB: [UInt8], materialRGB: [UInt8], elevation: Double, azimuth: Double, weight: Float) {
            self.albedoRGB = albedoRGB
            self.materialRGB = materialRGB
            self.elevation = elevation
            self.azimuth = azimuth
            self.weight = weight
        }
    }

    public struct Atlas: Sendable {
        /// Width and height of the exported albedo and material textures.
        public let size: Int
        public let albedoRGB: [UInt8]
        /// Paint channel order: metallic in R, roughness in G.
        public let materialRGB: [UInt8]
        /// Width and height of the coverage mask in `coverage`.
        ///
        /// Coverage is retained at the rasterization resolution so visibility
        /// diagnostics and IoU checks do not lose thin projected regions. It
        /// therefore does not necessarily equal `size`.
        public let coverageSize: Int
        public let coverage: [UInt8]
    }

    private struct Texel {
        let pixel: Int
        let position: SIMD4<Float>
    }

    private struct Projection {
        let texel: Int
        let imageX: Float
        let imageY: Float
        let weight: Float
    }

    private let renderer: PaintViewRenderer
    private let imageUV: [SIMD2<Float>]
    private let uvIndices: [Int32]

    /// Mesh UVs use the source convention with V measured from the bottom edge.
    public init(device: any MTLDevice, vertices: [SIMD3<Float>], faces: [Int32],
                uv: [SIMD2<Float>], uvIndices: [Int32]) throws {
        guard faces.count == uvIndices.count, !uv.isEmpty, uv.count <= Int32.max,
              uvIndices.allSatisfy({ $0 >= 0 && Int($0) < uv.count }),
              uv.allSatisfy({ (0...1).contains($0.x) && (0...1).contains($0.y) }) else {
            throw RuntimeError.invalidInput("Invalid Paint UV mesh")
        }
        renderer = try PaintViewRenderer(device: device, vertices: vertices, faces: faces)
        imageUV = uv.map { SIMD2($0.x, 1 - $0.y) }
        self.uvIndices = uvIndices
    }

    /// Uses the same cameras and visibility rules for albedo and material maps.
    /// Each camera's projection is released once its contributions have been merged.
    public func bake(views: [ViewPair], viewSize: Int = 512, renderSize: Int = 1024,
                     atlasSize: Int = 2048, checkpoint: (String) throws -> Void = { _ in }) throws -> Atlas {
        guard (2...2048).contains(viewSize), (2...2048).contains(renderSize),
              (2...4096).contains(atlasSize), atlasSize.isMultiple(of: 2),
              !views.isEmpty, views.allSatisfy({
                  $0.albedoRGB.count == viewSize * viewSize * 3 &&
                  $0.materialRGB.count == viewSize * viewSize * 3 && $0.weight.isFinite && $0.weight > 0
              }) else {
            throw RuntimeError.invalidInput("Invalid Paint bake views or extent")
        }
        // Keep the CPU result and release the UV raster before projecting the cameras.
        let texels = try autoreleasepool { try atlasTexels(size: atlasSize) }
        let pixelCount = atlasSize * atlasSize
        var albedo = [SIMD3<Float>](repeating: .zero, count: pixelCount)
        var material = albedo
        var weights = [Float](repeating: 0, count: pixelCount)

        for (index, pair) in views.enumerated() {
            try checkpoint("bake_view_\(index)_start")
            let camera = try PaintViewRenderer.Camera(elevation: pair.elevation, azimuth: pair.azimuth)
            let projected = try autoreleasepool {
                try project(texels: texels, camera: camera, size: renderSize, viewWeight: pair.weight)
            }
            let alreadyPainted = projected.reduce(into: 0) { count, sample in
                if weights[sample.texel] > 0 { count += 1 }
            }
            if projected.isEmpty || Double(alreadyPainted) / Double(projected.count) > 0.99 { continue }
            let alb = try PaintConditionPixels.resizeRGB(pair.albedoRGB, width: viewSize, height: viewSize, outputSize: renderSize)
            let mr = try PaintConditionPixels.resizeRGB(pair.materialRGB, width: viewSize, height: viewSize, outputSize: renderSize)
            for sample in projected {
                let pixel = sample.texel
                albedo[pixel] += Self.bilinear(alb, sample, size: renderSize) * sample.weight
                material[pixel] += Self.bilinear(mr, sample, size: renderSize) * sample.weight
                weights[pixel] += sample.weight
            }
        }
        var coverage = [UInt8](repeating: 0, count: pixelCount)
        for pixel in 0..<pixelCount {
            let denominator = max(weights[pixel], 1e-8)
            albedo[pixel] /= denominator
            material[pixel] /= denominator
            coverage[pixel] = weights[pixel] > 1e-8 ? 255 : 0
        }
        guard coverage.contains(255) else {
            throw RuntimeError.invalidInput("Paint projections did not cover the UV atlas")
        }
        try checkpoint("bake_albedo_inpaint_start")
        let rgb = try finish(albedo, mask: coverage, size: atlasSize)
        try checkpoint("bake_material_inpaint_start")
        let mr = try finish(material, mask: coverage, size: atlasSize)
        return Atlas(size: atlasSize / 2, albedoRGB: rgb, materialRGB: mr, coverageSize: atlasSize, coverage: coverage)
    }

    private func atlasTexels(size: Int) throws -> [Texel] {
        let clip = imageUV.map { SIMD4($0.x * 2 - 1, $0.y * 2 - 1, -1, 1) }
        let raster = try renderer.rasterize(clip: clip, width: size, height: size, uvIndices: uvIndices)
        let vertices = renderer.vertices
        let faces = renderer.faces
        var texels: [Texel] = []
        for (pixel, faceID) in raster.faceIDs.enumerated() where faceID > 0 {
            let start = 3 * (Int(faceID) - 1)
            let w = raster.weights(pixel)
            let position = vertices[Int(faces[start])] * w.x + vertices[Int(faces[start + 1])] * w.y
                         + vertices[Int(faces[start + 2])] * w.z
            if position.x.isFinite, position.y.isFinite, position.z.isFinite {
                texels.append(Texel(pixel: pixel, position: SIMD4(position, 1)))
            }
        }
        return texels
    }

    private func project(texels: [Texel], camera: PaintViewRenderer.Camera, size: Int,
                         viewWeight: Float) throws -> [Projection] {
        let vertices = renderer.vertices
        let faces = renderer.faces
        let raster = try renderer.rasterize(clip: vertices.map(camera.clip), width: size, height: size)
        let depthAtVertex = vertices.map { simd_dot(camera.z, SIMD4($0, 1)) }
        let front = -SIMD3(camera.z.x, camera.z.y, camera.z.z)
        var cosine: [Float] = []
        for index in stride(from: 0, to: faces.count, by: 3) {
            let a = vertices[Int(faces[index])]
            let b = vertices[Int(faces[index + 1])]
            let c = vertices[Int(faces[index + 2])]
            let normal = simd_cross(b - a, c - a)
            let value = simd_dot(normal, front) / max(simd_length(normal), 1e-8)
            cosine.append(value >= Float(cos(75.0 * .pi / 180)) ? value : 0)
        }
        var depth = [Float](repeating: 0, count: size * size)
        var minDepth = Float.infinity
        var maxDepth = -Float.infinity
        for (pixel, faceID) in raster.faceIDs.enumerated() where faceID > 0 {
            let start = 3 * (Int(faceID) - 1)
            let w = raster.weights(pixel)
            let value = w.x * depthAtVertex[Int(faces[start])]
                      + w.y * depthAtVertex[Int(faces[start + 1])]
                      + w.z * depthAtVertex[Int(faces[start + 2])]
            depth[pixel] = value
            minDepth = min(minDepth, value)
            maxDepth = max(maxDepth, value)
        }
        guard minDepth.isFinite, maxDepth.isFinite else { return [] }
        let extent = max(maxDepth - minDepth, 1e-8)
        let depthRGB = depth.enumerated().map { pixel, value -> UInt8 in
            if raster.faceIDs[pixel] == 0 { return 0 }
            return UInt8(min(255, max(0, (value - minDepth) / extent * 255)))
        }
        let background = raster.faceIDs.map { $0 == 0 ? UInt8(1) : UInt8(0) }
        let kernel = 2 * (size / 256) + 1
        var edges = [UInt8](repeating: 0, count: depth.count)
        var excludedEdges = edges
        var excludedSilhouette = edges
        guard depth_canny_u8(depthRGB, Int32(size), Int32(size), &edges) == 0,
              maximum8(edges, size, size, &excludedEdges, kernel) == 0,
              maximum8(background, size, size, &excludedSilhouette, kernel) == 0 else {
            throw RuntimeError.invalidInput("Paint bake visibility filters failed")
        }

        var projected: [Projection] = []
        for texel in texels {
            let x = simd_dot(camera.x, texel.position) * PaintViewRenderer.Camera.xyScale
            let y = simd_dot(camera.y, texel.position) * PaintViewRenderer.Camera.xyScale
            guard (abs(x) <= 1), (abs(y) <= 1) else { continue }
            let imageX = (x * 0.5 + 0.5) * Float(size)
            let imageY = (y * 0.5 + 0.5) * Float(size)
            let pixel = min(Int(imageY), size - 1) * size + min(Int(imageX), size - 1)
            let faceID = raster.faceIDs[pixel]
            guard faceID > 0, excludedEdges[pixel] == 0, excludedSilhouette[pixel] == 0,
                  abs(simd_dot(camera.z, texel.position) - depth[pixel]) < 3e-3 else { continue }
            let facing = cosine[Int(faceID) - 1]
            guard facing > 0 else { continue }
            let squared = facing * facing
            projected.append(Projection(texel: texel.pixel, imageX: imageX, imageY: imageY,
                                        weight: viewWeight * squared * squared))
        }
        return projected
    }

    private static func bilinear(_ rgb: [UInt8], _ sample: Projection, size: Int) -> SIMD3<Float> {
        let x = min(Int(sample.imageX), size - 1), y = min(Int(sample.imageY), size - 1)
        let tx = sample.imageX - Float(x), ty = sample.imageY - Float(y)
        let right = min(x + 1, size - 1), below = min(y + 1, size - 1)
        func color(_ x: Int, _ y: Int) -> SIMD3<Float> {
            let i = (y * size + x) * 3
            return SIMD3(Float(rgb[i]), Float(rgb[i + 1]), Float(rgb[i + 2])) / 255
        }
        return (color(x, y) * (1 - tx) + color(right, y) * tx) * (1 - ty)
             + (color(x, below) * (1 - tx) + color(right, below) * tx) * ty
    }

    private func finish(_ texture: [SIMD3<Float>], mask: [UInt8], size: Int) throws -> [UInt8] {
        let colors = texture.flatMap { [$0.x, $0.y, $0.z] }
        let positions = renderer.vertices.flatMap { [$0.x, $0.y, $0.z] }
        let uv = imageUV.flatMap { [$0.x, 1 - $0.y] }
        let dimension = Int32(size)
        var repaired = [Float](repeating: 0, count: colors.count)
        var repairedMask = [UInt8](repeating: 0, count: mask.count)
        guard h3d_mesh_inpaint_smooth(colors, mask, dimension, dimension,
                                      positions, Int32(renderer.vertices.count), uv, Int32(imageUV.count),
                                      renderer.faces, uvIndices, Int32(renderer.faces.count / 3),
                                      &repaired, &repairedMask) == 0 else {
            throw RuntimeError.invalidInput("Native Paint vertex inpainting failed")
        }
        let source = repaired.map { UInt8(min(255, max(0, $0 * 255))) }
        let holes = repairedMask.map { 255 - $0 }
        var filled = [UInt8](repeating: 0, count: source.count)
        guard uv_inpaint_ns3_u8(source, holes, dimension, dimension, &filled) == 0 else {
            throw RuntimeError.invalidInput("Native Paint UV inpainting failed")
        }
        let normalized = filled.map { Float($0) / 255 }
        let half = dimension / 2
        var downsampled = [Float](repeating: 0, count: Int(half * half) * 3)
        guard linear_rgb32(normalized, dimension, dimension, &downsampled, half, half) == 0 else {
            throw RuntimeError.invalidInput("Native Paint atlas downsampling failed")
        }
        return downsampled.map { UInt8(min(255, max(0, $0 * 255))) }
    }
}
