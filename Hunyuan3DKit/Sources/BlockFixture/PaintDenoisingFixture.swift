import Foundation
import Hunyuan3DKit
import MLX

public enum PaintDenoisingFixture {
    private static let steps = PaintDenoising.steps
    private static let azimuths = PaintDenoising.azimuths

    public enum Mode: String {
        case batched
        case bounded = "--bounded-eval"
        case staged = "--batched-stream-inner-weights"
        case sequential = "--sequential-cfg"
        case sequentialBounded = "--sequential-cfg-bounded"
        case sequentialStaged = "--stream-inner-weights"
    }

    public static func run(input: URL, weights: URL, config: URL, output: URL,
                           mode: Mode, frozenTrajectory: URL? = nil,
                           progress: (String) throws -> Void) throws {
        let streamWeights = mode == .staged || mode == .sequentialStaged
        let bounded = streamWeights || mode == .bounded || mode == .sequentialBounded
        let sequentialCFG = mode == .sequential || mode == .sequentialBounded || mode == .sequentialStaged
        try validateOutput(output)
        let fixture = try loadArrays(url: input)
        func tensor(_ key: String) throws -> MLXArray {
            guard let value = fixture[key] else { throw RuntimeError.missingTensor(key) }
            return value
        }
        let initial = try tensor("model_input")
        guard initial.shape == [36, 12, 64, 64], initial.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected Paint Quality model input")
        }
        var rope: [Int: (cos: MLXArray, sin: MLXArray)] = [:]
        for size in [384, 1536, 6144, 24576] {
            rope[size] = try (tensor("cos_\(size)"), tensor("sin_\(size)"))
        }
        let condition = try PaintDenoisingCondition(
            text: tensor("paint_text"), dino: tensor("paint_dino"),
            references: fixture.filter { $0.key.hasPrefix("down_") || $0.key.hasPrefix("mid_") || $0.key.hasPrefix("up_") },
            rotary: rope, referenceScales: MLXArray([Float(0), 1, 1]).asType(.float16), views: azimuths.count)
        var schedule = try PaintScheduler(config: config, steps: steps)
        try progress("load_start")
        let network = try PaintInnerUNet(safetensors: weights, streamWeights: streamWeights)
        try progress("load_end")
        var result = scheduleArrays(schedule)
        let frozen = try frozenTrajectory.map { try loadArrays(url: $0) }
        _ = try PaintDenoising.run(
            initial: initial, condition: condition, schedule: &schedule, network: network,
            sequentialCFG: sequentialCFG, bounded: bounded, frozen: frozen, progress: progress
        ) { index, noise, guided, latents in
            result["noise_\(index)"] = noise
            result["guided_\(index)"] = guided
            result["latent_\(index)"] = latents
        }
        eval(result)
        try save(arrays: result, url: output)
    }

    public static func replayScheduler(input: URL, config: URL, output: URL) throws {
        try validateOutput(output)
        let fixture = try loadArrays(url: input)
        guard var latent = fixture["initial_latents"], latent.shape == [12, 4, 64, 64], latent.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected Paint scheduler starting latents")
        }
        var schedule = try PaintScheduler(config: config, steps: steps)
        let guidance = try PaintGuidance(guidance: 3, azimuths: azimuths)
        var result = scheduleArrays(schedule)
        for (index, timestep) in schedule.timesteps.enumerated() {
            guard let noise = fixture["noise_\(index)"], noise.shape == [36, 4, 64, 64] else {
                throw RuntimeError.invalidInput("Missing or invalid noise for Paint step \(index)")
            }
            let guided = try guidance.combine(noise)
            latent = try schedule.step(prediction: guided, timestep: timestep, sample: latent)
            eval(guided, latent)
            result["guided_\(index)"] = guided
            result["latent_\(index)"] = latent
        }
        try save(arrays: result, url: output)
    }

    private static func scheduleArrays(_ schedule: PaintScheduler) -> [String: MLXArray] {
        ["timestep": MLXArray(schedule.timesteps.map(Int32.init)), "sigma": MLXArray(schedule.sigmas)]
    }

    private static func validateOutput(_ output: URL) throws {
        guard !FileManager.default.fileExists(atPath: output.path) else {
            throw RuntimeError.invalidInput("Paint denoising output already exists")
        }
    }
}
