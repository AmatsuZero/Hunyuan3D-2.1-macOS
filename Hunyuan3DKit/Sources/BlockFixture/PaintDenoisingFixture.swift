import CryptoKit
import Foundation
import Hunyuan3DKit
import MLX

public enum PaintDenoisingFixture {
    private static let steps = PaintDenoising.steps
    private static let azimuths = PaintDenoising.azimuths
    private static let firstResNetKeys: Set<String> = [
        "time_embedding.embedding", "time_embedding.linear_1", "time_embedding.input", "time_embedding.linear_2",
        "conv_in", "down_0_resnet_0.norm1", "down_0_resnet_0.conv1", "down_0_resnet_0.time_emb_proj",
        "down_0_resnet_0.silu1", "down_0_resnet_0.conv1_pre_bias",
        "down_0_resnet_0.norm2", "down_0_resnet_0.conv2", "down_0_resnet_0.output", "down_0_0_0.residual",
    ]
    private static let firstSpatialKeys: Set<String> = [
        "down_0_resnet_0.output", "down_0_0_0.norm", "down_0_0_0.proj_in",
        "down_0_0_0.transformer_out", "down_0_0_0.proj_out", "down_0_0_0.residual",
    ]
    private static let firstSpatialTransformerKeys: Set<String> = [
        "down_0_resnet_0.output",
        "down_0_0_0.norm1", "down_0_0_0.self_attention_delta", "down_0_0_0.self_attention",
        "down_0_0_0.self_albedo_input", "down_0_0_0.self_material_input",
        "down_0_0_0.self_albedo_q", "down_0_0_0.self_albedo_k", "down_0_0_0.self_albedo_v",
        "down_0_0_0.self_albedo_attention", "down_0_0_0.self_albedo_out",
        "down_0_0_0.self_material_q", "down_0_0_0.self_material_k", "down_0_0_0.self_material_v",
        "down_0_0_0.self_material_attention", "down_0_0_0.self_material_out",
        "down_0_0_0.reference_attention_delta", "down_0_0_0.reference_attention",
        "down_0_0_0.multiview_attention_delta", "down_0_0_0.multiview_attention",
        "down_0_0_0.norm2", "down_0_0_0.text_attention_delta", "down_0_0_0.text_attention",
        "down_0_0_0.dino_attention_delta", "down_0_0_0.dino_attention",
        "down_0_0_0.norm3", "down_0_0_0.feed_forward_delta",
        "down_0_0_0.transformer_out", "down_0_0_0.proj_out", "down_0_0_0.residual",
    ]

    private static let firstSpatialReferenceMultiviewKeys: Set<String> = [
        "down_0_0_0.reference_input", "down_0_0_0.reference_q", "down_0_0_0.reference_k",
        "down_0_0_0.reference_albedo_v", "down_0_0_0.reference_material_v",
        "down_0_0_0.reference_albedo_sdpa", "down_0_0_0.reference_material_sdpa",
        "down_0_0_0.reference_albedo_out", "down_0_0_0.reference_material_out",
        "down_0_0_0.multiview_q", "down_0_0_0.multiview_k", "down_0_0_0.multiview_v",
        "down_0_0_0.multiview_q_rotary", "down_0_0_0.multiview_k_rotary",
        "down_0_0_0.multiview_sdpa", "down_0_0_0.multiview_out",
    ]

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
                           diagnosticOutput: URL? = nil, traceFirstResNet: Bool = false,
                           traceFirstSpatial: Bool = false, traceSpatialProjInAll: Bool = false,
                           traceFirstSpatialTransformerBranch: Int? = nil,
                           traceFirstReferenceMultiview: Bool = false,
                           substituteFirstSpatialProjIn: URL? = nil,
                           substituteFirstSelfAttentionQKV: URL? = nil,
                           recordSelfAttentionQKVDonorSHA256: ((String) -> Void)? = nil,
                           substituteFirstReferenceMultiviewDeltas: URL? = nil,
                           recordReferenceMultiviewDeltasDonorSHA256: ((String) -> Void)? = nil,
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
        guard !(traceFirstResNet && (traceFirstSpatial || traceSpatialProjInAll)),
              !(traceFirstSpatial && traceSpatialProjInAll) else {
            throw RuntimeError.invalidInput("Select only one Paint frozen step trace")
        }
        guard substituteFirstSpatialProjIn == nil || traceSpatialProjInAll else {
            throw RuntimeError.invalidInput("Paint proj_in substitution requires all three projection traces")
        }
        if let branch = traceFirstSpatialTransformerBranch {
            guard (0..<3).contains(branch), traceSpatialProjInAll, substituteFirstSpatialProjIn != nil else {
                throw RuntimeError.invalidInput("Paint Transformer tracing requires one branch (0...2), all projection traces, and a proj_in donor")
            }
        }
        guard substituteFirstSelfAttentionQKV == nil || traceFirstSpatialTransformerBranch != nil else {
            throw RuntimeError.invalidInput("Paint Q/K/V substitution requires a selected Transformer trace branch")
        }
        guard !traceFirstReferenceMultiview || traceFirstSpatialTransformerBranch != nil else {
            throw RuntimeError.invalidInput("Paint Reference/Multiview tracing requires a selected Transformer trace branch")
        }
        guard substituteFirstReferenceMultiviewDeltas == nil || traceFirstReferenceMultiview else {
            throw RuntimeError.invalidInput("Paint Reference/Multiview delta substitution requires its trace")
        }
        var traceKeys: Set<String>
        let tracePrefix: String
        if traceSpatialProjInAll {
            let suffixes = substituteFirstSpatialProjIn == nil ? ["proj_in"] : ["proj_in", "proj_in_consumed"]
            var keys = Set((0..<3).flatMap { branch in
                suffixes.map { "branch_\(branch).down_0_0_0.\($0)" }
            })
            if let branch = traceFirstSpatialTransformerBranch {
                keys.formUnion(firstSpatialTransformerKeys.map { "branch_\(branch).\($0)" })
                if traceFirstReferenceMultiview {
                    keys.formUnion(firstSpatialReferenceMultiviewKeys.map { "branch_\(branch).\($0)" })
                }
                if substituteFirstSelfAttentionQKV != nil {
                    for path in ["albedo", "material"] {
                        for operand in ["q", "k", "v"] {
                            keys.insert("branch_\(branch).down_0_0_0.self_\(path)_\(operand)_consumed")
                        }
                    }
                }
            }
            traceKeys = keys
            tracePrefix = "first_spatial_all"
        } else {
            traceKeys = traceFirstSpatial ? firstSpatialKeys : firstResNetKeys
            tracePrefix = traceFirstSpatial ? "first_spatial" : "first_resnet"
        }
        let traceEnabled = traceFirstResNet || traceFirstSpatial || traceSpatialProjInAll
        guard !traceEnabled || (frozenStep != nil && mode == .sequentialStaged && stageCacheBytes == 0) else {
            throw RuntimeError.invalidInput("Paint tracing requires a frozen step and streaming sequential CFG")
        }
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
        let donor: MLXArray?
        if let donorURL = substituteFirstSpatialProjIn {
            let tensors = try loadArrays(url: donorURL)
            guard tensors.count == 1, let projection = tensors["proj_in"],
                  projection.shape == [12, 4096, 320], projection.dtype == .float16 else {
                throw RuntimeError.invalidInput("Expected one FP16 first spatial proj_in donor tensor")
            }
            donor = projection
        } else {
            donor = nil
        }
        let attentionDonor: (branch: Int, tensors: PaintSelfAttentionQKV)?
        var frozenMetadata: [String: String] = [:]
        if let url = substituteFirstSelfAttentionQKV, let branch = traceFirstSpatialTransformerBranch {
            let arrays = try loadArrays(url: url)
            func operand(_ key: String) throws -> MLXArray {
                guard let value = arrays[key], value.shape == [6, 4096, 320], value.dtype == .float16 else {
                    throw RuntimeError.invalidInput("Expected FP16 Paint Q/K/V donor \(key) with shape [6, 4096, 320]")
                }
                return value
            }
            func qkv(_ path: String) throws -> PaintAttentionQKV {
                try (operand(path + "_q"), operand(path + "_k"), operand(path + "_v"))
            }
            guard arrays.count == 6 else {
                throw RuntimeError.invalidInput("Expected exactly six Paint Q/K/V donor tensors")
            }
            attentionDonor = try (branch, (albedo: qkv("albedo"), material: qkv("material")))
            let sha256 = try SHA256.hash(data: Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined()
            frozenMetadata["self_attention_qkv_donor_sha256"] = sha256
            recordSelfAttentionQKVDonorSHA256?(sha256)
        } else {
            attentionDonor = nil
        }
        let referenceMultiviewDonor: (branch: Int, tensors: PaintReferenceMultiviewDeltas)?
        if let url = substituteFirstReferenceMultiviewDeltas, let branch = traceFirstSpatialTransformerBranch {
            let arrays = try loadArrays(url: url)
            let expectedKeys: Set<String> = ["reference_attention_delta", "multiview_attention_delta"]
            guard !arrays.isEmpty, Set(arrays.keys).isSubset(of: expectedKeys),
                  arrays.values.allSatisfy({ $0.shape == [12, 4096, 320] && $0.dtype == .float16 }) else {
                throw RuntimeError.invalidInput("Expected one or both FP16 Reference/Multiview delta donors with shape [12, 4096, 320]")
            }
            referenceMultiviewDonor = (branch, (reference: arrays["reference_attention_delta"],
                                                multiview: arrays["multiview_attention_delta"]))
            traceKeys.formUnion(arrays.keys.map { "branch_\(branch).down_0_0_0.\($0)_consumed" })
            let sha256 = try SHA256.hash(data: Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined()
            frozenMetadata["reference_multiview_deltas_donor_sha256"] = sha256
            recordReferenceMultiviewDeltasDonorSHA256?(sha256)
        } else {
            referenceMultiviewDonor = nil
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
            // Hold only the selected arrays. Evaluate on publication
            // so tracing does not add a materialization boundary to inference.
            var trace: [String: MLXArray] = [:]
            var duplicateTraceKey = false
            let record: ((Int, String, MLXArray) -> Void)? = traceEnabled ? { branch, key, value in
                guard (traceSpatialProjInAll || branch == 0) else { return }
                let capturedKey = traceSpatialProjInAll ? "branch_\(branch).\(key)" : key
                guard traceKeys.contains(capturedKey) else { return }
                if trace.updateValue(value, forKey: capturedKey) != nil { duplicateTraceKey = true }
            } : nil
            try progress("step_\(index)_start")
            let noise = try sequentialCFG
                ? network.predictSequential(sample: frozenInput, timestep: timestep, conditions: condition,
                                            bounded: bounded, reuseStages: mode == .reuseStages,
                                            firstSpatialProjIn: donor,
                                            firstSelfAttentionQKV: attentionDonor,
                                            firstReferenceMultiviewDeltas: referenceMultiviewDonor,
                                            firstReferenceMultiviewBranch: traceFirstReferenceMultiview
                                                ? traceFirstSpatialTransformerBranch : nil,
                                            blockCompleted: { branch, block in
                    try progress("step_\(index)_branch_\(branch)_\(block)_end")
                }, branchCompleted: { branch in
                    try progress("step_\(index)_branch_\(branch)_end")
                }, diagnostic: record)
                : network.predict(sample: frozenInput, timestep: timestep, conditions: condition,
                                  bounded: bounded) { block in
                    try progress("step_\(index)_batched_\(block)_end")
                }
            let guided = try PaintGuidance(guidance: 3, azimuths: azimuths).combine(noise)
            eval(noise, guided)
            if traceEnabled, duplicateTraceKey || Set(trace.keys) != traceKeys {
                throw RuntimeError.invalidInput("Incomplete or duplicate Paint frozen step trace")
            }
            var tensors = ["model_input": frozenInput, "timestep": MLXArray([Int32(timestep)]),
                           "noise_\(index)": noise, "guided_\(index)": guided]
            for (key, value) in trace { tensors["\(tracePrefix).\(key)"] = value }
            try stepOutput.publish(tensors, metadata: frozenMetadata)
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
