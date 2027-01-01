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
        case reuseStages = "--reuse-inner-stages"

        public var streamWeights: Bool {
            self == .staged || self == .sequentialStaged || self == .reuseStages
        }
    }

    public static func run(input: URL, weights: URL, config: URL, output: URL,
                           mode: Mode, frozenTrajectory: URL? = nil, frozenStep: Int? = nil,
                           diagnosticOutput: URL? = nil,
                           weightAccess: ((String, Int) -> Void)? = nil,
                           stageCacheBytes: Int = 0, cacheAccess: ((Int, Bool) -> Void)? = nil,
                           canRetain: ((Int) -> Bool)? = nil,
                           progress: (String) throws -> Void) throws {
        guard stageCacheBytes == 0 || mode == .sequentialStaged else {
            throw RuntimeError.invalidInput("Stage residency is limited to sequential streaming")
        }
        let bounded = mode.streamWeights || mode == .bounded || mode == .sequentialBounded
        let sequentialCFG = mode == .sequential || mode == .sequentialBounded
            || mode == .sequentialStaged || mode == .reuseStages
        let stepOutput: PaintFixtureOutput?
        if let frozenStep {
            guard (0..<steps).contains(frozenStep), frozenTrajectory != nil, diagnosticOutput == nil else {
                throw RuntimeError.invalidInput("Expected a frozen step index from 0 to 14, a trajectory and no layer diagnostic directory")
            }
            stepOutput = try PaintFixtureOutput(output)
        } else {
            try validateOutput(output)
            stepOutput = nil
        }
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
        let frozenInput: MLXArray?
        if let index = frozenStep, let frozenTrajectory {
            let frozen = try loadArrays(url: frozenTrajectory)
            if index == 0 {
                frozenInput = initial
            } else {
                let key = "latent_\(index - 1)"
                guard let previous = frozen[key], previous.shape == [12, 4, 64, 64],
                      previous.dtype == .float16 else {
                    throw RuntimeError.invalidInput("Expected Float16 frozen \(key) with shape [12, 4, 64, 64]")
                }
                frozenInput = concatenated([concatenated([previous, previous, previous], axis: 0),
                                            initial[0..., 4...]], axis: 1)
            }
        } else {
            frozenInput = nil
        }
        try progress("load_start")
        let network = try PaintInnerUNet(safetensors: weights, streamWeights: mode.streamWeights,
                                         weightAccess: weightAccess, stageCacheBytes: stageCacheBytes,
                                         cacheAccess: cacheAccess, canRetain: canRetain)
        try progress("load_end")
        if let index = frozenStep, let frozenInput, let stepOutput {
            let timestep = schedule.timesteps[index]
            try progress("step_\(index)_start")
            let noise = try sequentialCFG
                ? network.predictSequential(sample: frozenInput, timestep: timestep, conditions: condition,
                                            bounded: bounded, reuseStages: mode == .reuseStages,
                                            blockCompleted: { branch, block in
                    try progress("step_\(index)_branch_\(branch)_\(block)_end")
                }, branchCompleted: { branch in
                    try progress("step_\(index)_branch_\(branch)_end")
                })
                : network.predict(sample: frozenInput, timestep: timestep, conditions: condition,
                                  bounded: bounded) { block in
                    try progress("step_\(index)_batched_\(block)_end")
                }
            let guided = try PaintGuidance(guidance: 3, azimuths: azimuths).combine(noise)
            eval(noise, guided)
            try stepOutput.publish(["model_input": frozenInput, "timestep": MLXArray([Int32(timestep)]),
                                    "noise_\(index)": noise, "guided_\(index)": guided])
            try progress("step_\(index)_end")
            return
        }
        let frozen = try frozenTrajectory.map { try loadArrays(url: $0) }
        var diagnostics: [String: MLXArray] = [:]
        var duplicateDiagnostic: String?
        let diagnosticStep = ProcessInfo.processInfo.environment["HY3D_PAINT_DIAGNOSTIC_STEP"].flatMap(Int.init)
        let diagnosticBranch = ProcessInfo.processInfo.environment["HY3D_PAINT_DIAGNOSTIC_BRANCH"].flatMap(Int.init)
        _ = try PaintDenoising.run(
            initial: initial, condition: condition, schedule: &schedule, network: network,
            sequentialCFG: sequentialCFG, bounded: bounded, reuseStages: mode == .reuseStages,
            frozen: frozen, progress: progress,
            trajectory: { trajectory in
            try save(arrays: trajectory, url: output)
            },
            diagnostic: diagnosticOutput.map { _ in { step, branch, key, value in
                guard diagnosticStep == nil || diagnosticStep == step,
                      diagnosticBranch == nil || diagnosticBranch == branch else { return }
                guard key.hasPrefix("up_3_2_0.") else { return }
                let name = "step_\(step)_branch_\(branch)_\(key)"
                if diagnostics.updateValue(value, forKey: name) != nil {
                    duplicateDiagnostic = duplicateDiagnostic ?? name
                }
            } }
        )
        if let diagnosticOutput {
            if let duplicateDiagnostic {
                throw RuntimeError.invalidInput("Duplicate Paint diagnostic key: \(duplicateDiagnostic)")
            }
            try FileManager.default.createDirectory(at: diagnosticOutput, withIntermediateDirectories: true)
            try save(arrays: diagnostics, url: diagnosticOutput.appendingPathComponent("up-3-2-0.safetensors"))
        }
    }

    public static func replayScheduler(input: URL, config: URL, output: URL) throws {
        try validateOutput(output)
        let fixture = try loadArrays(url: input)
        guard var latent = fixture["initial_latents"], latent.shape == [12, 4, 64, 64], latent.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected Paint scheduler starting latents")
        }
        var schedule = try PaintScheduler(config: config, steps: steps)
        let guidance = try PaintGuidance(guidance: 3, azimuths: azimuths)
        var result = PaintDenoising.scheduleArrays(schedule)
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

    private static func validateOutput(_ output: URL) throws {
        guard !FileManager.default.fileExists(atPath: output.path) else {
            throw RuntimeError.invalidInput("Paint denoising output already exists")
        }
    }
}
