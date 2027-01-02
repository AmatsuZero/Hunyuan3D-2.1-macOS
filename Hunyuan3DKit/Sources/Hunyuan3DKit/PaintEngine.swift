import Foundation
import Metal
import MLX

/// Six-view Quality Paint on a pre-unwrapped mesh and a white-composited 512 × 512 RGB8 reference.
public struct PaintEngine {
    public static let bakeWeights: [Float] = [1, 0.1, 0.5, 0.1, 0.05, 0.05]

    /// Runtime model policy. Balanced q8 remains explicit opt-in because its
    /// measured replay quality does not satisfy the default Quality gate.
    public enum ExecutionPolicy: String, Sendable {
        case quality
        case balancedQ8 = "balanced-q8"

        fileprivate func validate(_ assets: Assets) throws {
            switch self {
            case .quality:
                guard case .dense = assets.dino,
                      case .quality = assets.referenceUNet,
                      case .dense = assets.innerUNet else {
                    throw RuntimeError.invalidInput(
                        "Quality policy requires dense DINO, quality Reference UNet, and dense Inner UNet")
                }
            case .balancedQ8:
                guard case .q8Bundle = assets.dino,
                      case .fp16Bundle = assets.referenceUNet,
                      case .q8Bundle = assets.innerUNet else {
                    throw RuntimeError.invalidInput(
                        "Balanced q8 policy requires DINO q8, Reference FP16 bundle, and Inner UNet q8")
                }
            }
        }
    }

    public struct Assets: Sendable {
        public let vae: URL
        public let vaeConfig: URL
        public let dino: PaintDINOCondition.Source
        public let conditions: URL
        public let referenceUNet: PaintReferenceUNet.Source
        public let innerUNet: PaintInnerUNet.Source
        public let scheduler: URL

        public init(vae: URL, vaeConfig: URL, dino: PaintDINOCondition.Source, conditions: URL,
                    referenceUNet: PaintReferenceUNet.Source, innerUNet: PaintInnerUNet.Source, scheduler: URL) {
            self.vae = vae
            self.vaeConfig = vaeConfig
            self.dino = dino
            self.conditions = conditions
            self.referenceUNet = referenceUNet
            self.innerUNet = innerUNet
            self.scheduler = scheduler
        }
    }

    public struct Output {
        public let pixels: MLXArray
        public let finalLatents: MLXArray
        public let atlas: PaintTextureBaker.Atlas
    }

    /// One diffusion step emitted by bounded trajectory capture.
    ///
    /// A consumer that only needs telemetry should process the step and release
    /// its references before the callback returns.
    public struct TrajectoryStep {
        public let index: Int
        public let timestep: Int
        public let noise: MLXArray
        public let guided: MLXArray
        public let latent: MLXArray
    }

    public static func generate(
        device: any MTLDevice, assets: Assets, vertices: [SIMD3<Float>], faces: [Int32],
        uv: [SIMD2<Float>], referenceRGB: [UInt8], initialLatents: MLXArray,
        policy: ExecutionPolicy = .quality,
        snapshot: (([String: MLXArray]) throws -> Void)? = nil,
        trajectory: (([String: MLXArray]) throws -> Void)? = nil,
        trajectoryStep: ((TrajectoryStep) throws -> Void)? = nil,
        progress: (String) throws -> Void
    ) throws -> Output {
        try policy.validate(assets)
        guard referenceRGB.count == 512 * 512 * 3 else {
            throw RuntimeError.invalidInput("Expected a 512 × 512 Paint RGB8 reference")
        }
        guard initialLatents.shape == [12, 4, 64, 64], initialLatents.dtype == .float16,
              initialLatents.asArray(Float.self).allSatisfy(\.isFinite) else {
            throw RuntimeError.invalidInput("Paint Quality requires twelve FP16 initial latents")
        }
        guard uv.count == vertices.count, uv.allSatisfy({ (0...1).contains($0.x) && (0...1).contains($0.y) }) else {
            throw RuntimeError.invalidInput("Expected one normalized Paint UV per vertex")
        }
        let final = try denoise(device: device, assets: assets, vertices: vertices, faces: faces,
                                referenceRGB: referenceRGB, initialLatents: initialLatents,
                                snapshot: snapshot, trajectory: trajectory,
                                trajectoryStep: trajectoryStep, progress: progress)
        Memory.clearCache()
        try progress("denoise_released")
        let pixels = try decode(assets: assets, latents: final, progress: progress)
        Memory.clearCache()
        try progress("decode_released")
        let viewBytes = 512 * 512 * 3
        let bytes = pixels.asArray(UInt8.self)
        let pairs = PaintGeometry.cameras.enumerated().map { index, camera in
            let first = index * viewBytes
            let second = first + 6 * viewBytes
            return PaintTextureBaker.ViewPair(albedoRGB: Array(bytes[first..<(first + viewBytes)]),
                                              materialRGB: Array(bytes[second..<(second + viewBytes)]),
                                              elevation: camera.elevation, azimuth: camera.azimuth,
                                              weight: bakeWeights[index])
        }
        try progress("bake_start")
        let baker = try PaintTextureBaker(device: device, vertices: vertices, faces: faces, uv: uv, uvIndices: faces)
        let atlas = try baker.bake(views: pairs, checkpoint: progress)
        try progress("bake_end")
        return Output(pixels: pixels, finalLatents: final, atlas: atlas)
    }

    private static func denoise(
        device: any MTLDevice, assets: Assets, vertices: [SIMD3<Float>], faces: [Int32],
        referenceRGB: [UInt8], initialLatents: MLXArray,
        snapshot: (([String: MLXArray]) throws -> Void)?,
        trajectory: (([String: MLXArray]) throws -> Void)?,
        trajectoryStep: ((TrajectoryStep) throws -> Void)?, progress: (String) throws -> Void
    ) throws -> MLXArray {
        try progress("render_start")
        let maps = try PaintGeometry.render(device: device, vertices: vertices, faces: faces)
        try progress("render_end")
        let conditionLatents = try encode(assets: assets, reference: referenceRGB, normals: maps.normals,
                                          positions: maps.positions, progress: progress)
        Memory.clearCache()
        let projected = try dino(assets: assets, reference: referenceRGB, progress: progress)
        Memory.clearCache()
        let references = try PaintReferenceUNet.streamCache(
            source: assets.referenceUNet, reference: conditionLatents[0..<1], conditions: assets.conditions,
            checkpoint: progress)
        Memory.clearCache()
        try progress("position_indices_start")
        let positions = MLXArray(maps.positions, [6, 512, 512, 3])
        let rotary = try PaintConditionTensors.rotary(positions: positions, device: device)
        try progress("position_indices_end")

        let mapsLatents = concatenated([conditionLatents[1..<7], conditionLatents[7..<13]], axis: 1)
        let geometry = repeated(mapsLatents.expandedDimensions(axis: 0), count: 6, axis: 0).reshaped(36, 8, 64, 64)
        let rows = concatenated([initialLatents, initialLatents, initialLatents], axis: 0)
        let initial = concatenated([rows, geometry], axis: 1)
        eval(initial)
        let condition = try PaintDenoisingCondition(
            text: text(assets.conditions), dino: projected, references: references, rotary: rotary,
            referenceScales: MLXArray([Float(0), 1, 1]).asType(.float16), views: PaintGeometry.cameras.count)
        if let snapshot {
            var tensors = references
            tensors["model_input"] = initial
            tensors["paint_text"] = condition.text
            tensors["paint_dino"] = projected
            for (length, pair) in rotary {
                tensors["cos_\(length)"] = pair.cos
                tensors["sin_\(length)"] = pair.sin
            }
            try snapshot(tensors)
        }

        var schedule = try PaintScheduler(config: assets.scheduler, steps: PaintDenoising.steps)
        try progress("denoise_load_start")
        let network = try PaintInnerUNet(streaming: assets.innerUNet)
        try progress("denoise_start")
        let final = try PaintDenoising.run(
            initial: initial, condition: condition, schedule: &schedule, network: network,
            sequentialCFG: true, bounded: true, progress: progress, trajectory: trajectory,
            trajectoryStep: trajectoryStep.map { callback in
                { step in
                    try callback(TrajectoryStep(index: step.index, timestep: step.timestep,
                                                noise: step.noise, guided: step.guided, latent: step.latent))
                }
            })
        try progress("denoise_end")
        return final
    }

    private static func encode(assets: Assets, reference: [UInt8], normals: [UInt8], positions: [UInt8],
                               progress: (String) throws -> Void) throws -> MLXArray {
        try progress("encode_load_start")
        let encoder = try PaintVAEEncoder(safetensors: assets.vae, config: assets.vaeConfig)
        try progress("encode_start")
        let input = MLXArray(reference + normals + positions, [13, 512, 512, 3])
        let latents = try encoder.encode(rgb: input)
        eval(latents)
        try progress("encode_end")
        return latents
    }

    private static func dino(assets: Assets, reference: [UInt8],
                             progress: (String) throws -> Void) throws -> MLXArray {
        try progress("dino_load_start")
        let encoder = try PaintDINOCondition(source: assets.dino, conditions: assets.conditions)
        try progress("dino_start")
        let pixels = try PaintDINOCondition.pixelValues(referenceRGB: reference)
        let projected = try encoder.projectCFG(hidden: encoder.encode(pixelValues: pixels))
        try progress("dino_end")
        return projected
    }

    private static func text(_ url: URL) throws -> MLXArray {
        let bundle = try ModelWeights(safetensors: url)
        func load(_ name: String) throws -> MLXArray {
            let value = try bundle.tensor("learned_text_clip_" + name)
            guard value.shape == [77, 1024], value.dtype == .float16 else {
                throw RuntimeError.invalidInput("Unexpected Paint text conditioning")
            }
            return value
        }
        let albedo = try broadcast(load("albedo"), to: [6, 77, 1024])
        let material = try broadcast(load("mr"), to: [6, 77, 1024])
        let generation = repeated(concatenated([albedo, material]).expandedDimensions(axis: 0),
                                  count: 3, axis: 0).reshaped(36, 77, 1024)
        eval(generation)
        return generation
    }

    private static func decode(assets: Assets, latents: MLXArray,
                               progress: (String) throws -> Void) throws -> MLXArray {
        try progress("decode_load_start")
        let decoder = try PaintVAEDecoder(safetensors: assets.vae, config: assets.vaeConfig)
        try progress("decode_start")
        let pixels = try PaintVAEDecoder.rgb8(decoder.decode(latents: latents))
        eval(pixels)
        try progress("decode_end")
        return pixels
    }
}
