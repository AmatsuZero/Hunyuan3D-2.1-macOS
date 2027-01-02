import Darwin
import BlockFixture
import Foundation
import Hunyuan3DKit
import Metal
import MLX

func report(_ event: String) throws {
    try FileHandle.standardOutput.write(contentsOf: telemetry(event, includeMLX: true))
}

private final class DenoisingMetrics {
    private var loads = 0
    private var stages = 0
    private var logicalBytes = 0
    private var retainedBytes = 0
    private var hitCount = 0
    private var hitBytes = 0
    let streamWeights: Bool
    let stageCacheBytes: Int
    let residency: PaintResidency?

    init(streamWeights: Bool, stageCacheBytes: Int, residency: PaintResidency?) {
        self.stageCacheBytes = stageCacheBytes
        self.streamWeights = streamWeights
        self.residency = residency
    }

    func record(_ stage: String, bytes: Int) {
        if stage == "time_embedding" { loads += 1 }
        stages += 1
        logicalBytes += bytes
    }

    func recordCache(bytes: Int, hit: Bool) {
        retainedBytes = bytes
        if hit {
            hitCount += 1
            hitBytes += bytes
        }
    }

    func append(to row: inout [String: Any], includeWeights: Bool) {
        if streamWeights && includeWeights {
            row["inner_weight_loads"] = loads
            row["inner_stage_accesses"] = stages
            row["inner_logical_bytes"] = logicalBytes
            row["inner_cache_limit_bytes"] = stageCacheBytes
            row["inner_retained_bytes"] = retainedBytes
            row["inner_cache_hits"] = hitCount
            row["inner_cache_hit_bytes"] = hitBytes
            residency?.append(to: &row)
        }
        #if os(macOS)
        row["thermal_state"] = switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
        // Process-wide I/O includes other files and can stay flat for cached weights.
        if let bytes = processDiskReadBytes() {
            row["process_disk_read_bytes"] = bytes
        }
        #endif
    }

    #if os(macOS)
    private func processDiskReadBytes() -> UInt64? {
        withUnsafeTemporaryAllocation(byteCount: MemoryLayout<rusage_info_v2>.stride,
                                      alignment: MemoryLayout<rusage_info_v2>.alignment) { raw in
            let status = raw.withMemoryRebound(to: rusage_info_t?.self) { buffer in
                proc_pid_rusage(getpid(), RUSAGE_INFO_V2, buffer.baseAddress!)
            }
            guard status == 0 else { return nil }
            return raw.load(as: rusage_info_v2.self).ri_diskio_bytesread
        }
    }
    #endif
}

private func telemetry(_ event: String, includeMLX: Bool, denoising: DenoisingMetrics? = nil,
                       round: Int? = nil) throws -> Data {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let capacity = Int(count)
    let status = withUnsafeMutablePointer(to: &info) { pointer in
        pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    guard status == KERN_SUCCESS, count >= 38 else {
        throw RuntimeError.invalidInput("TASK_VM_INFO footprint unavailable")
    }
    var row: [String: Any] = [
        "event": event, "returned_count": count, "phys_footprint_bytes": info.phys_footprint,
        "system_uptime_s": ProcessInfo.processInfo.systemUptime,
    ]
    if let round { row["round"] = round }
    if let rasterDevice {
        row["metal_allocated_bytes"] = rasterDevice.currentAllocatedSize
    }
    if includeMLX {
        row["mlx_active_bytes"] = Memory.activeMemory
        row["mlx_cache_bytes"] = Memory.cacheMemory
        row["mlx_peak_bytes"] = Memory.peakMemory
    }
    if let denoising {
        let step = event.wholeMatch(of: /step_[0-9]+_(start|end)/) != nil
        if step || event == "round_start" || event == "round_released" {
            denoising.append(to: &row, includeWeights: step)
        }
    }
    var data = try JSONSerialization.data(withJSONObject: row, options: .sortedKeys)
    data.append(0x0A)
    return data
}

private func withFootprintSampling(denoising: DenoisingMetrics? = nil, round: Int? = nil,
                                   _ operation: ((String) throws -> Void) throws -> Void) throws {
    let queue = DispatchQueue(label: "hunyuan.footprint")
    let sampler = DispatchSource.makeTimerSource(queue: queue)
    sampler.schedule(deadline: .now(), repeating: .milliseconds(50), leeway: .milliseconds(5))
    sampler.setEventHandler {
        try? FileHandle.standardOutput.write(contentsOf: telemetry("sample", includeMLX: false, round: round))
    }
    sampler.resume()
    defer {
        sampler.cancel()
        queue.sync {}
    }
    try operation { event in
        let data = try telemetry(event, includeMLX: true, denoising: denoising, round: round)
        try queue.sync {
            try FileHandle.standardOutput.write(contentsOf: data)
        }
    }
}

func runAlphaCommand(_ operation: () throws -> Void) {
    do {
        try operation()
    } catch {
        FileHandle.standardError.write(Data("Shape Alpha: \(error.localizedDescription)\n".utf8))
        exit(EXIT_FAILURE)
    }
}

let args = CommandLine.arguments
let command = args.dropFirst().first
let repeatPrefix = "--repeat="
if command != "--paint-denoise", args.dropFirst(2).contains(where: { $0.hasPrefix(repeatPrefix) }) {
    FileHandle.standardError.write(Data("--repeat requires --paint-denoise\n".utf8))
    exit(EXIT_FAILURE)
}
private let rasterDevice: (any MTLDevice)? = switch command {
case "--paint-geometry", "--paint-bake", "--paint-engine", "--offline-pipeline": MTLCreateSystemDefaultDevice()
default: nil
}
let reportsMLX = command?.hasPrefix("--") == true
    && command != "--shape-bundle-validate" && command != "--shape-bundle-validate-q4"
    && command != "--shape-alpha-self-test" && command != "--shape-alpha-generation-self-test"
if reportsMLX {
    Memory.cacheLimit = 64 * 1024 * 1024
    Memory.peakMemory = 0
    try report("start")
}
switch command {
case "--paint-conv1-frozen", "--paint-spatial-proj-in-frozen", "--paint-self-attention-output-frozen",
     "--paint-operators-frozen", "--paint-denoise", "--paint-denoise-frozen", "--paint-scheduler", "--paint-dino", "--paint-dino-q8", "--paint-bake",
     "--paint-vae-encode", "--paint-vae-decode", "--paint-geometry", "--paint-reference", "--paint-engine", "--offline-pipeline":
    do {
        if command == "--offline-pipeline" {
            let values = Array(args.dropFirst(2))
            guard values.count >= 5, values.prefix(5).allSatisfy({ !$0.hasPrefix("--") }) else {
                throw RuntimeError.invalidInput("Expected FOREGROUND REFERENCE_RGB8 INITIAL_LATENTS MANIFEST_JSON NEW_OUTPUT [--stop-before-paint] [--shape-steps=N] [--shape-resolution=N]")
            }
            let options = Array(values.dropFirst(5))
            var stopBeforePaint = false
            var shapeSteps = 15
            var shapeResolution = 32
            for option in options {
                if option == "--stop-before-paint" {
                    stopBeforePaint = true
                } else if option.hasPrefix("--shape-steps="), let n = Int(option.dropFirst("--shape-steps=".count)), (1...50).contains(n) {
                    shapeSteps = n
                } else if option.hasPrefix("--shape-resolution="), let n = Int(option.dropFirst("--shape-resolution=".count)), (16...80).contains(n) {
                    shapeResolution = n
                } else {
                    throw RuntimeError.invalidInput("Unknown --offline-pipeline option: \(option)")
                }
            }
            try withFootprintSampling { _ in
                try OfflinePipelineFixture.run(
                    foreground: URL(fileURLWithPath: values[0]),
                    referenceRGBFile: URL(fileURLWithPath: values[1]),
                    initialLatentsFile: URL(fileURLWithPath: values[2]),
                    manifestURL: URL(fileURLWithPath: values[3]),
                    outputDir: URL(fileURLWithPath: values[4]),
                    shapeSteps: shapeSteps,
                    shapeResolution: shapeResolution,
                    stopBeforePaint: stopBeforePaint,
                    progress: { try report($0) }
                )
            }
            break
        }
        let paths = args.dropFirst(2).map { URL(fileURLWithPath: $0) }
        if command == "--paint-conv1-frozen" {
            guard paths.count == 2, !args.dropFirst(2).contains(where: { $0.hasPrefix("--") }) else {
                throw RuntimeError.invalidInput("Expected conv1 operands and new output")
            }
            try PaintConv1Fixture.run(input: paths[0], output: paths[1])
            break
        }
        if command == "--paint-spatial-proj-in-frozen" {
            guard paths.count == 2, !args.dropFirst(2).contains(where: { $0.hasPrefix("--") }) else {
                throw RuntimeError.invalidInput("Expected frozen first spatial projection operands and new output")
            }
            try PaintOperatorFixture.runSpatialProjIn(input: paths[0], output: paths[1])
            break
        }
        if command == "--paint-self-attention-output-frozen" {
            guard paths.count == 2, !args.dropFirst(2).contains(where: { $0.hasPrefix("--") }) else {
                throw RuntimeError.invalidInput("Expected frozen self-attention output projection operands and new output")
            }
            try PaintOperatorFixture.runSelfAttentionOutput(input: paths[0], output: paths[1])
            break
        }
        if command == "--paint-operators-frozen" {
            guard paths.count == 4, !args.dropFirst(2).contains(where: { $0.hasPrefix("--") }) else {
                throw RuntimeError.invalidInput("Expected timestep operands, conv2 operands, weights and output")
            }
            try PaintOperatorFixture.run(time: paths[0], conv: paths[1], weights: paths[2], output: paths[3])
            break
        }
        if command == "--paint-engine" {
            let values = Array(args.dropFirst(2))
            let options = Array(values.dropFirst(3))
            let capture = options.contains("--capture-trajectory")
            let balanced = options.contains("--balanced-q8")
            guard values.count >= 3, values.prefix(3).allSatisfy({ !$0.hasPrefix("--") }),
                  options.allSatisfy({ $0 == "--capture-trajectory" || $0 == "--balanced-q8" }) else {
                throw RuntimeError.invalidInput("Expected Paint fixture, assets JSON, new output and optional --capture-trajectory/--balanced-q8")
            }
            try withFootprintSampling { progress in
                try PaintEngineFixture.run(input: URL(fileURLWithPath: values[0]),
                                           assets: URL(fileURLWithPath: values[1]),
                                           output: URL(fileURLWithPath: values[2]),
                                           balancedQ8: balanced,
                                           captureTrajectory: capture, progress: progress)
            }
            break
        }
        if command == "--paint-reference" {
            guard paths.count == 4, !args.dropFirst(2).contains(where: { $0.hasPrefix("--") }) else {
                throw RuntimeError.invalidInput("Expected Paint VAE latents, reference weights, conditions and output")
            }
            try withFootprintSampling { progress in
                try PaintReferenceFixture.run(input: paths[0], weights: paths[1], conditions: paths[2],
                                              output: paths[3], progress: progress)
            }
            break
        }
        if command == "--paint-vae-encode" || command == "--paint-vae-decode" {
            guard paths.count == 4, !args.dropFirst(2).contains(where: { $0.hasPrefix("--") }) else {
                throw RuntimeError.invalidInput("Expected Paint VAE input, weights, config and output")
            }
            let run = command == "--paint-vae-encode" ? PaintVAEFixture.encode : PaintVAEFixture.decode
            try withFootprintSampling { progress in
                try run(paths[0], paths[1], paths[2], paths[3], progress)
            }
            break
        }
        if command == "--paint-bake" || command == "--paint-geometry" {
            guard paths.count == 2, !args.dropFirst(2).contains(where: { $0.hasPrefix("--") }) else {
                throw RuntimeError.invalidInput("Expected a Paint fixture and a new output path")
            }
            let run = command == "--paint-bake" ? PaintBakeFixture.run : PaintGeometryFixture.run
            try withFootprintSampling { progress in
                try run(paths[0], paths[1], progress)
            }
            break
        }
        if command == "--paint-dino" || command == "--paint-dino-q8" {
            let packed = command == "--paint-dino-q8"
            guard paths.count == (packed ? 4 : 5), !args.dropFirst(2).contains(where: { $0.hasPrefix("--") }) else {
                throw RuntimeError.invalidInput("Expected reference RGB8, DINO bundle or weights and config, conditions and output")
            }
            let source: PaintDINOCondition.Source = packed
                ? .q8Bundle(paths[1]) : .dense(weights: paths[1], config: paths[2])
            try withFootprintSampling { progress in
                try PaintDINOFixture.run(input: paths[0], source: source, conditions: paths[paths.count - 2],
                                         output: paths[paths.count - 1], progress: progress)
            }
            break
        }
        if command == "--paint-scheduler" {
            guard paths.count == 3 else {
                throw RuntimeError.invalidInput("Expected Python trajectory, scheduler config and output")
            }
            try PaintDenoisingFixture.replayScheduler(input: paths[0], config: paths[1], output: paths[2])
            break
        }
        let frozen = command == "--paint-denoise-frozen"
        let required = frozen ? 5 : 4
        let substitutionPrefix = "--substitute-first-spatial-proj-in="
        let qkvSubstitutionPrefix = "--substitute-first-self-attention-qkv="
        let referenceMultiviewSubstitutionPrefix = "--substitute-first-reference-multiview-deltas="
        var options = Array(args.dropFirst(required + 2))
        let substitutionPaths = options.compactMap { argument -> String? in
            guard argument.hasPrefix(substitutionPrefix) else { return nil }
            return String(argument.dropFirst(substitutionPrefix.count))
        }
        options.removeAll { $0.hasPrefix(substitutionPrefix) }
        let qkvPaths = options.compactMap { argument -> String? in
            guard argument.hasPrefix(qkvSubstitutionPrefix) else { return nil }
            return String(argument.dropFirst(qkvSubstitutionPrefix.count))
        }
        options.removeAll { $0.hasPrefix(qkvSubstitutionPrefix) }
        let referenceMultiviewPaths = options.compactMap { argument -> String? in
            guard argument.hasPrefix(referenceMultiviewSubstitutionPrefix) else { return nil }
            return String(argument.dropFirst(referenceMultiviewSubstitutionPrefix.count))
        }
        options.removeAll { $0.hasPrefix(referenceMultiviewSubstitutionPrefix) }
        let traceFirstResNet = options.last == "--trace-first-resnet"
        let traceFirstSpatial = options.last == "--trace-first-spatial"
        let transformerTracePrefix = "--trace-first-spatial-transformer="
        let transformerReferenceMultiviewPrefix = "--trace-first-spatial-transformer-refmv="
        let transformerBranch: Int?
        let traceReferenceMultiview: Bool
        if let flag = options.last, flag.hasPrefix(transformerReferenceMultiviewPrefix) {
            guard let branch = Int(flag.dropFirst(transformerReferenceMultiviewPrefix.count)),
                  (0..<3).contains(branch), !substitutionPaths.isEmpty else {
                throw RuntimeError.invalidInput("Paint Reference/Multiview tracing requires one branch (0...2) and a proj_in donor")
            }
            transformerBranch = branch
            traceReferenceMultiview = true
        } else if let flag = options.last, flag.hasPrefix(transformerTracePrefix) {
            guard let branch = Int(flag.dropFirst(transformerTracePrefix.count)), (0..<3).contains(branch),
                  !substitutionPaths.isEmpty else {
                throw RuntimeError.invalidInput("Paint Transformer tracing requires one branch (0...2) and a proj_in donor")
            }
            transformerBranch = branch
            traceReferenceMultiview = false
        } else {
            transformerBranch = nil
            traceReferenceMultiview = false
        }
        let traceSpatialProjInAll = options.last == "--trace-spatial-proj-in-all" || transformerBranch != nil
        let traceEnabled = traceFirstResNet || traceFirstSpatial || traceSpatialProjInAll
        let pathCount = paths.count - substitutionPaths.count - qkvPaths.count - referenceMultiviewPaths.count
            - (traceEnabled ? 1 : 0)
        guard (required ... required + 2).contains(pathCount),
              !args.dropFirst(2).prefix(required).contains(where: { $0.hasPrefix("--") }) else {
            throw RuntimeError.invalidInput("Expected conditions, weights, config, output, optional trajectory and one mode")
        }
        guard substitutionPaths.isEmpty ||
                (substitutionPaths.count == 1 && substitutionPaths[0].hasPrefix("/") && traceSpatialProjInAll) else {
            throw RuntimeError.invalidInput("Paint proj_in substitution requires one absolute donor path and a spatial trace")
        }
        let substitutionURL = substitutionPaths.first.map { URL(fileURLWithPath: $0) }
        guard qkvPaths.isEmpty || (qkvPaths.count == 1 && qkvPaths[0].hasPrefix("/") && transformerBranch != nil) else {
            throw RuntimeError.invalidInput("Paint Q/K/V substitution requires one absolute donor path and a selected Transformer trace branch")
        }
        let qkvSubstitutionURL = qkvPaths.first.map { URL(fileURLWithPath: $0) }
        guard referenceMultiviewPaths.isEmpty ||
                (referenceMultiviewPaths.count == 1 && referenceMultiviewPaths[0].hasPrefix("/") && traceReferenceMultiview) else {
            throw RuntimeError.invalidInput("Paint Reference/Multiview substitution requires one absolute donor path and a Reference/Multiview trace")
        }
        let referenceMultiviewSubstitutionURL = referenceMultiviewPaths.first.map { URL(fileURLWithPath: $0) }
        let stepPrefix = "--step="
        var modeOptions = traceEnabled ? Array(options.dropLast()) : options
        let frozenStep: Int?
        if let flag = modeOptions.last, flag.hasPrefix(stepPrefix) {
            guard frozen, let index = Int(flag.dropFirst(stepPrefix.count)), (0..<15).contains(index) else {
                throw RuntimeError.invalidInput("--step requires --paint-denoise-frozen and an index from 0 to 14")
            }
            frozenStep = index
            modeOptions.removeLast()
        } else {
            frozenStep = nil
        }
        let option = modeOptions.first ?? "batched"
        if traceEnabled, frozenStep == nil || modeOptions != ["--stream-inner-weights"] {
            throw RuntimeError.invalidInput("Paint tracing requires --stream-inner-weights and a frozen --step")
        }
        let prefix = "--retain-inner-mib="
        let mode: PaintDenoisingFixture.Mode
        let budget: Int
        let adaptive = option == "--adaptive-inner-weights"
        let device = adaptive ? MTLCreateSystemDefaultDevice() : nil
        if adaptive {
            mode = .sequentialStaged
            budget = PaintResidency.cacheLimit
        } else if option.hasPrefix(prefix) {
            let unit = 1024 * 1024
            guard let mib = Int(option.dropFirst(prefix.count)), (0 ... Int.max / unit).contains(mib) else {
                throw RuntimeError.invalidInput("Expected a nonnegative Inner UNet budget in MiB")
            }
            mode = .sequentialStaged
            budget = mib * unit
        } else if let selected = PaintDenoisingFixture.Mode(rawValue: option) {
            mode = selected
            budget = 0
        } else {
            throw RuntimeError.invalidInput("Unknown Paint denoising mode")
        }
        func replay(output: URL, round: Int? = nil) throws {
            let residency = adaptive ? PaintResidency { .live(device: device) } : nil
            let metrics = DenoisingMetrics(streamWeights: mode.streamWeights, stageCacheBytes: budget,
                                           residency: residency)
            func boundary(_ event: String) throws {
                let data = try telemetry(event, includeMLX: true, denoising: metrics, round: round)
                try FileHandle.standardOutput.write(contentsOf: data)
            }
            func run() throws {
                try withFootprintSampling(denoising: metrics, round: round) { progress in
                    try PaintDenoisingFixture.run(input: paths[0], weights: paths[1], config: paths[2], output: output,
                                                  mode: mode, frozenTrajectory: frozen ? paths[4] : nil, frozenStep: frozenStep,
                                                  diagnosticOutput: ProcessInfo.processInfo.environment["HY3D_PAINT_DIAGNOSTIC_DIR"].map { URL(fileURLWithPath: $0) },
                                                  traceFirstResNet: traceFirstResNet,
                                                  traceFirstSpatial: traceFirstSpatial,
                                                  traceSpatialProjInAll: traceSpatialProjInAll,
                                                  traceFirstSpatialTransformerBranch: transformerBranch,
                                                  traceFirstReferenceMultiview: traceReferenceMultiview,
                                                  substituteFirstSpatialProjIn: substitutionURL,
                                                  substituteFirstSelfAttentionQKV: qkvSubstitutionURL,
                                                  substituteFirstReferenceMultiviewDeltas: referenceMultiviewSubstitutionURL,
                                                  weightAccess: mode.streamWeights ? metrics.record : nil,
                                                  stageCacheBytes: budget, cacheAccess: metrics.recordCache,
                                                  canRetain: residency?.permits, progress: progress)
                }
            }
            guard round != nil else { return try run() }
            Memory.peakMemory = 0
            try boundary("round_start")
            do {
                defer { Memory.clearCache() }
                try autoreleasepool { try run() }
            }
            try boundary("round_released")
        }
        if modeOptions.count == 2, let flag = modeOptions.last {
            guard !frozen, mode == .sequentialStaged, flag.hasPrefix(repeatPrefix),
                  let count = Int(flag.dropFirst(repeatPrefix.count)), (2...10).contains(count),
                  flag == "\(repeatPrefix)\(count)" else {
                throw RuntimeError.invalidInput("Expected --stream-inner-weights, --adaptive-inner-weights or --retain-inner-mib=N followed by --repeat=2...10")
            }
            let directory = paths[3]
            guard mkdir(directory.path, 0o700) == 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            for round in 1...count {
                let output = directory.appendingPathComponent("round-\(round).safetensors")
                let temporary = directory.appendingPathComponent("\(UUID()).safetensors")
                defer { try? FileManager.default.removeItem(at: temporary) }
                try replay(output: temporary, round: round)
                guard renamex_np(temporary.path, output.path, UInt32(RENAME_EXCL)) == 0 else {
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
            }
        } else {
            try replay(output: paths[3])
        }
    } catch {
        FileHandle.standardError.write(Data("Paint replay: \(error)\n".utf8))
        exit(EXIT_FAILURE)
    }
case "--shape-bundle-validate" where args.count == 3, "--shape-bundle-validate-q4" where args.count == 3:
    runAlphaCommand {
        let bundle = try ShapeBundle.validate(at: URL(fileURLWithPath: args[2], isDirectory: true),
                                              dit: command == "--shape-bundle-validate-q4" ? .q4 : .q8)
        let json = try JSONSerialization.data(withJSONObject: [
            "manifest_sha256": bundle.manifestSHA256,
            "conditioner": bundle.conditioner.lastPathComponent,
            "dit": bundle.dit.lastPathComponent,
            "vae": bundle.vae.lastPathComponent,
        ], options: .sortedKeys)
        print(String(decoding: json, as: UTF8.self))
    }
case "--shape-alpha-self-test" where args.count == 3:
    let passed = try ShapeAlphaFixture.checkBundles(in: URL(fileURLWithPath: args[2], isDirectory: true))
    let json = try JSONSerialization.data(withJSONObject: ["passed": passed], options: .sortedKeys)
    print(String(decoding: json, as: UTF8.self))
case "--shape-alpha-generation-self-test" where args.count == 3:
    let passed = try ShapeAlphaFixture.checkGeneration(in: URL(fileURLWithPath: args[2], isDirectory: true))
    let json = try JSONSerialization.data(withJSONObject: ["passed": passed], options: .sortedKeys)
    print(String(decoding: json, as: UTF8.self))
case "--shape-alpha" where args.count == 4, "--shape-alpha-q4" where args.count == 4:
    runAlphaCommand {
        _ = try ShapeFixture.runAlpha(directory: URL(fileURLWithPath: args[2], isDirectory: true),
                                     outputRoot: URL(fileURLWithPath: args[3], isDirectory: true),
                                     runID: UUID(), precision: command == "--shape-alpha-q4" ? .q4 : .q8,
                                     progress: report)
    }
case "--shape-alpha-parity" where args.count == 4, "--shape-alpha-parity-q4" where args.count == 4:
    runAlphaCommand {
        try ShapeFixture.runAlphaParity(directory: URL(fileURLWithPath: args[2]),
                                         output: URL(fileURLWithPath: args[3]),
                                         precision: command == "--shape-alpha-parity-q4" ? .q4 : .q8, progress: report)
    }
case "--shape-alpha-parity-grid48" where args.count == 4:
    runAlphaCommand {
        try ShapeFixture.runAlphaParity(directory: URL(fileURLWithPath: args[2]),
                                         output: URL(fileURLWithPath: args[3]),
                                         profile: .grid48Experiment, progress: report)
    }
case "--shape-surface-parity" where args.count == 4:
    try ShapeFixture.runSurfaceParity(input: URL(fileURLWithPath: args[2]),
                                       output: URL(fileURLWithPath: args[3]))
case "--packed-block" where args.count == 4, "--packed-block-q4" where args.count == 4:
    runAlphaCommand {
        try ShapeFixture.runBlock(directory: URL(fileURLWithPath: args[2]),
                                  output: URL(fileURLWithPath: args[3]),
                                  precision: command == "--packed-block-q4" ? .q4 : .q8)
    }
case "--packed-prediction" where args.count == 4:
    try ShapeFixture.runPrediction(directory: URL(fileURLWithPath: args[2]),
                                   output: URL(fileURLWithPath: args[3])) {
        try report("evaluated_block_\($0)")
    }
case "--shape-condition" where args.count == 4:
    try ShapeFixture.runCondition(directory: URL(fileURLWithPath: args[2]),
                                  output: URL(fileURLWithPath: args[3]))
case "--shape-decode" where args.count == 4:
    try ShapeFixture.runDecode(directory: URL(fileURLWithPath: args[2]),
                               output: URL(fileURLWithPath: args[3]), progress: report)
case "--shape-vae-parity" where args.count == 4:
    try ShapeFixture.runVAEParity(directory: URL(fileURLWithPath: args[2]),
                                  output: URL(fileURLWithPath: args[3]))
case "--shape-generate" where args.count == 4:
    try ShapeFixture.runGeneration(directory: URL(fileURLWithPath: args[2]),
                                   output: URL(fileURLWithPath: args[3]), progress: report)
case _ where args.count == 3 && command?.hasPrefix("--") == false:
    guard let device = MTLCreateSystemDefaultDevice() else { throw RuntimeError.missingRasterizer }
    let library = try loadRasterizer(device: device)
    guard !library.functionNames.isEmpty else { throw RuntimeError.missingRasterizer }
    try BlockFixture.run(input: URL(fileURLWithPath: args[1]), output: URL(fileURLWithPath: args[2]))
    print("rasterizer functions \(library.functionNames.sorted())")
default:
    print("BlockParity --paint-bake INPUT OUTPUT")
    print("BlockParity --paint-engine INPUT ASSETS_JSON OUTPUT [--capture-trajectory] [--balanced-q8]")
    print("BlockParity --offline-pipeline FOREGROUND REFERENCE_RGB8 INITIAL_LATENTS MANIFEST_JSON OUTPUT [--stop-before-paint] [--shape-steps=N] [--shape-resolution=N]")
    print("BlockParity --paint-geometry INPUT OUTPUT")
    print("BlockParity --paint-reference LATENTS WEIGHTS CONDITIONS OUTPUT")
    print("BlockParity --paint-vae-encode INPUT WEIGHTS CONFIG OUTPUT")
    print("BlockParity --paint-vae-decode INPUT WEIGHTS CONFIG OUTPUT")
    print("BlockParity --paint-dino REFERENCE_RGB8 WEIGHTS CONFIG CONDITIONS OUTPUT")
    print("BlockParity --paint-dino-q8 REFERENCE_RGB8 BUNDLE CONDITIONS OUTPUT")
    print("BlockParity --paint-operators-frozen TIMESTEP_OPERANDS CONV2_OPERANDS WEIGHTS OUTPUT")
    print("BlockParity --paint-conv1-frozen CONV1_OPERANDS OUTPUT")
    print("BlockParity --paint-spatial-proj-in-frozen PROJ_IN_OPERANDS OUTPUT")
    print("BlockParity --paint-denoise CONDITIONS WEIGHTS CONFIG OUTPUT [MODE]")
    print("BlockParity --paint-denoise CONDITIONS WEIGHTS CONFIG NEW_DIRECTORY (--stream-inner-weights|--adaptive-inner-weights|--retain-inner-mib=N) --repeat=2...10")
    print("BlockParity --paint-denoise-frozen CONDITIONS WEIGHTS CONFIG OUTPUT PYTHON_TRAJECTORY [MODE] [--step=0...14] [--trace-first-resnet|--trace-first-spatial|--trace-spatial-proj-in-all|--trace-first-spatial-transformer=0...2|--trace-first-spatial-transformer-refmv=0...2] [--substitute-first-spatial-proj-in=/absolute/PATH]")
    print("  Transformer tracing also accepts --substitute-first-self-attention-qkv=/absolute/PATH")
    print("  Reference/Multiview tracing also accepts --substitute-first-reference-multiview-deltas=/absolute/PATH")
    print("  Sequential streaming modes: --stream-inner-weights, --adaptive-inner-weights, --reuse-inner-stages or --retain-inner-mib=N")
    print("BlockParity --paint-scheduler PYTHON_TRAJECTORY CONFIG OUTPUT")
    print("BlockParity [--shape-bundle-validate|--shape-bundle-validate-q4] BUNDLE")
    print("BlockParity [--shape-alpha-self-test|--shape-alpha-generation-self-test] FIXTURES")
    print("BlockParity [--packed-block|--packed-block-q4|--packed-prediction|--shape-condition|--shape-decode|--shape-vae-parity|--shape-generate] INPUT OUTPUT")
    print("BlockParity [--shape-alpha|--shape-alpha-q4|--shape-alpha-parity|--shape-alpha-parity-q4|--shape-alpha-parity-grid48|--shape-surface-parity] INPUT OUTPUT")
    exit(EXIT_FAILURE)
}
if reportsMLX {
    try report("complete")
    Memory.clearCache()
    try report("released")
}
