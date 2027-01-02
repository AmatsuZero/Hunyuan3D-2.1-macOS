import BlockFixture
import CryptoKit
import Foundation
import Darwin
import Hunyuan3DKit
import Metal
import MLX
import UIKit
import Combine

/// Snapshot of system memory, Jetsam headroom, Metal allocations, and thermal state.
struct MemorySnapshot: Codable, Identifiable {
    let id = UUID()
    let timestamp: TimeInterval
    let label: String
    let physicalMemoryMiB: Double
    let physFootprintMiB: Double
    let osProcAvailableMiB: Double
    let internalMiB: Double
    let compressedMiB: Double
    let metalRecommendedWorkingSetMiB: Double
    let metalCurrentAllocatedMiB: Double
    let cpuProbeAllocatedMiB: Double
    let metalProbeAllocatedMiB: Double
    let thermalState: String
    let didReceiveMemoryWarning: Bool
    let increasedLimitRequested: Bool
    let mlxActiveBytes: Int
    let mlxCacheBytes: Int
    let mlxPeakBytes: Int
    let elapsedSeconds: Double?
    let iterations: Int?
    let rasterizerFixture: RasterizerFixture.Receipt?
}

enum MemoryProbeTelemetry {
    static func physicalMemoryMiB() -> Double {
        Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0)
    }

    /// Reads XNU task_vm_info.phys_footprint — the same metric used by iOS Jetsam.
    static func taskVMInfo() -> (footprint: Double, internalMem: Double, compressed: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kerr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kerr == KERN_SUCCESS,
              count >= 38 else { return (-1, -1, -1) }
        let mib = 1024.0 * 1024.0
        return (
            Double(info.phys_footprint) / mib,
            Double(info.internal) / mib,
            Double(info.compressed) / mib
        )
    }

    static func osProcAvailableMiB() -> Double {
        #if os(iOS) || os(visionOS)
        return Double(os_proc_available_memory()) / (1024.0 * 1024.0)
        #else
        return -1
        #endif
    }

    static func thermalStateName() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    static func capture(
        label: String,
        device: MTLDevice?,
        cpuAllocatedBytes: Int,
        metalAllocatedBytes: Int,
        warningFlag: Bool,
        elapsedSeconds: Double?,
        iterations: Int?,
        rasterizerFixture: RasterizerFixture.Receipt?
    ) -> MemorySnapshot {
        let vm = taskVMInfo()
        let mib = 1024.0 * 1024.0
        return MemorySnapshot(
            timestamp: Date().timeIntervalSince1970,
            label: label,
            physicalMemoryMiB: physicalMemoryMiB(),
            physFootprintMiB: vm.footprint,
            osProcAvailableMiB: osProcAvailableMiB(),
            internalMiB: vm.internalMem,
            compressedMiB: vm.compressed,
            metalRecommendedWorkingSetMiB: device.map { Double($0.recommendedMaxWorkingSetSize) / mib } ?? -1,
            metalCurrentAllocatedMiB: device.map { Double($0.currentAllocatedSize) / mib } ?? -1,
            cpuProbeAllocatedMiB: Double(cpuAllocatedBytes) / mib,
            metalProbeAllocatedMiB: Double(metalAllocatedBytes) / mib,
            thermalState: thermalStateName(),
            didReceiveMemoryWarning: warningFlag,
            increasedLimitRequested: increasedLimitRequested,
            mlxActiveBytes: Memory.activeMemory,
            mlxCacheBytes: Memory.cacheMemory,
            mlxPeakBytes: Memory.peakMemory,
            elapsedSeconds: elapsedSeconds,
            iterations: iterations,
            rasterizerFixture: rasterizerFixture
        )
    }

    private static var increasedLimitRequested: Bool {
        #if MEMORY_LIMIT_REQUESTED
        true
        #else
        false
        #endif
    }
}

/// Safe, stepped allocation & sustained GPU compute probe for real iOS / iPadOS devices.
/// Always stops when `os_proc_available_memory()` drops below `safetyReserveMiB` or upon memory warning.
@MainActor
final class MemoryProbeRunner: ObservableObject {
    @Published var snapshots: [MemorySnapshot] = []
    @Published var isRunning = false
    @Published var statusMessage = "Idle"
    let logURL = URL.documentsDirectory.appendingPathComponent("memory-probe-\(UUID().uuidString).jsonl")

    private let device = MTLCreateSystemDefaultDevice()
    private var commandQueue: MTLCommandQueue?
    private var cpuChunks: [Data] = []
    private var metalChunks: [MTLBuffer] = []
    private var warningObserver: NSObjectProtocol?
    private var sawMemoryWarning = false
    private var log: FileHandle?
    private var shapeStop: ShapeAlphaStop?
    private var paintStop: ShapeAlphaStop?

    init() {
        if FileManager.default.createFile(atPath: logURL.path, contents: nil) {
            log = try? FileHandle(forWritingTo: logURL)
        }
        commandQueue = device?.makeCommandQueue()
        warningObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] notification in
            let injectedStop = notification.object as? ShapeAlphaStop
            Task { @MainActor in
                if let injectedStop, injectedStop !== self?.paintStop { return }
                self?.sawMemoryWarning = true
                self?.shapeStop?.request(.memoryWarning)
                self?.paintStop?.request(.memoryWarning, injected: injectedStop != nil)
                self?.record(injectedStop == nil ? "didReceiveMemoryWarning" : "testMemoryWarningReceived")
            }
        }
    }

    deinit {
        if let warningObserver {
            NotificationCenter.default.removeObserver(warningObserver)
        }
    }

    private var cpuBytes: Int { cpuChunks.reduce(0) { $0 + $1.count } }
    private var metalBytes: Int { metalChunks.reduce(0) { $0 + $1.length } }

    func record(_ label: String, elapsed: Double? = nil, iterations: Int? = nil,
                rasterizerFixture: RasterizerFixture.Receipt? = nil) {
        let snap = MemoryProbeTelemetry.capture(
            label: label,
            device: device,
            cpuAllocatedBytes: cpuBytes,
            metalAllocatedBytes: metalBytes,
            warningFlag: sawMemoryWarning,
            elapsedSeconds: elapsed,
            iterations: iterations,
            rasterizerFixture: rasterizerFixture
        )
        snapshots.append(snap)
        do {
            guard let log else { throw CocoaError(.fileWriteUnknown) }
            var data = try JSONEncoder().encode(snap)
            data.append(0x0a)
            try log.write(contentsOf: data)
            try log.synchronize()
        } catch {
            NSLog("MemoryProbe could not persist %@: %@", label, error.localizedDescription)
        }
    }

    func reset() {
        cpuChunks.removeAll(keepingCapacity: false)
        metalChunks.removeAll(keepingCapacity: false)
        sawMemoryWarning = false
        record("after_release")
        statusMessage = "Released all probe buffers"
    }

    func verifyRasterizerLibrary(runFixture: Bool = false) {
        guard let device else {
            record("rasterizer_library_not_found")
            return
        }
        do {
            let kernels = try loadRasterizer(device: device)
            let required: Set<String> = ["rasterize_depth", "assign_faces", "assign_faces_tiebreak", "compute_barycentric"]
            guard required.isSubset(of: Set(kernels.functionNames)) else {
                record("rasterizer_kernel_missing")
                return
            }
            record("rasterizer_library_loaded")
            if runFixture {
                let result = try RasterizerFixture.run(device: device, library: kernels)
                record(result.matchesExpected ? "rasterizer_fixture_passed" : "rasterizer_fixture_failed",
                       rasterizerFixture: result)
            }
        } catch RuntimeError.missingRasterizer {
            record("rasterizer_library_not_found")
        } catch {
            NSLog("rasterizer metallib: %@", error.localizedDescription)
            record(runFixture ? "rasterizer_fixture_failed" : "rasterizer_library_load_failed")
        }
    }

    func runBlockFixture() {
        let directory = URL.documentsDirectory.appendingPathComponent("round2-block-fixture", isDirectory: true)
        let input = directory.appendingPathComponent("input.safetensors")
        let output = directory.appendingPathComponent("swift-output.safetensors")
        guard !FileManager.default.fileExists(atPath: output.path) else {
            record("block_fixture_output_exists")
            return
        }
        do {
            record("block_fixture_start")
            try BlockFixture.run(input: input, output: output)
            record("block_fixture_complete")
        } catch {
            NSLog("Block fixture: %@", error.localizedDescription)
            record("block_fixture_failed")
        }
    }

    func runPackedShapeFixture(fullPrediction: Bool) {
        let name = fullPrediction ? "shape-packed-prediction" : "shape-packed-block"
        let directory = URL.documentsDirectory.appendingPathComponent(name, isDirectory: true)
        let previousLimit = Memory.cacheLimit
        Memory.cacheLimit = 64 * 1024 * 1024
        Memory.peakMemory = 0
        defer {
            Memory.clearCache()
            Memory.cacheLimit = previousLimit
            record("\(name)_released")
        }
        do {
            let outputName: String
            if let requestedID = ProcessInfo.processInfo.environment["MEMORY_PROBE_PACKED_RUN_ID"] {
                guard let runID = UUID(uuidString: requestedID) else {
                    throw CocoaError(.fileWriteInvalidFileName)
                }
                outputName = "swift-output-\(runID.uuidString).safetensors"
            } else {
                outputName = "swift-output.safetensors"
            }
            let output = directory.appendingPathComponent(outputName)
            record("\(name)_start")
            if fullPrediction {
                try ShapeFixture.runPrediction(directory: directory, output: output) { block in
                    self.record("\(name)_block_\(block)")
                    if MemoryProbeTelemetry.osProcAvailableMiB() < 384 {
                        throw CocoaError(.fileReadTooLarge)
                    }
                }
            } else {
                try ShapeFixture.runBlock(directory: directory, output: output)
            }
            record("\(name)_complete")
        } catch {
            NSLog("%@: %@", name, error.localizedDescription)
            record("\(name)_failed")
        }
    }

    func runShapeGeneration() async {
        guard !isRunning, UIApplication.shared.applicationState == .active else { return }
        isRunning = true
        let stop = ShapeAlphaStop()
        shapeStop = stop
        defer {
            shapeStop = nil
            isRunning = false
        }
        statusMessage = "Generating Shape GLB"
        let directory = URL.documentsDirectory.appendingPathComponent("shape-generate", isDirectory: true)
        let outputRoot = URL.documentsDirectory.appendingPathComponent("shape-runs", isDirectory: true)
        let systemVersion = UIDevice.current.systemVersion
        let profile: ShapeAlphaProfile = ProcessInfo.processInfo.arguments.contains("--probe-shape-grid-48")
            ? .grid48Experiment : .baseline
        record("shape_generation_start")
        let task = Task.detached(priority: .userInitiated) {
            do {
                return try ShapeRunRecorder.run(directory: directory, outputRoot: outputRoot,
                                                systemVersion: systemVersion, profile: profile, stop: stop)
            } catch {
                NSLog("Shape generation: %@", String(describing: error))
                return false
            }
        }
        let success = await withTaskCancellationHandler {
            await task.value
        } onCancel: {
            stop.request(.userCancelled)
        }
        record(success ? "shape_generation_complete" : "shape_generation_failed")
        statusMessage = success ? "Shape GLB saved" : "Shape generation stopped"
    }

    func cancelShapeGeneration() { shapeStop?.request(.userCancelled) }

    func leaveGenerationForeground() {
        shapeStop?.request(.leftForeground)
        paintStop?.request(.leftForeground)
    }

    var isRunningPaint: Bool { isRunning && paintStop != nil }

    func cancelPaintValidation(injected: Bool = false) {
        paintStop?.request(.userCancelled, injected: injected)
    }

    var isGeneratingShape: Bool { isRunning && shapeStop != nil }

    func runOfflinePipeline(stopBeforePaint: Bool = false, cancelAfterEvent: String? = nil) async {
        guard !isRunning, UIApplication.shared.applicationState == .active else { return }
        let arguments = ProcessInfo.processInfo.arguments
        guard arguments.count >= 3, let runID = UUID(uuidString: arguments[arguments.count - 2]) else {
            statusMessage = "Supply one experiment UUID before --probe-offline-pipeline"
            return
        }
        let stop = ShapeAlphaStop()
        paintStop = stop
        isRunning = true
        let previousIdleTimer = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        defer {
            UIApplication.shared.isIdleTimerDisabled = previousIdleTimer
            paintStop = nil
            isRunning = false
        }
        statusMessage = "Running OfflinePipeline (\(runID.uuidString))"
        let root = URL.documentsDirectory.appendingPathComponent("offline-pipeline-\(runID.uuidString)", isDirectory: true)
        let outcome = await Task.detached(priority: .userInitiated) {
            OfflinePipelineDeviceRun.execute(root: root, stop: stop, stopBeforePaint: stopBeforePaint, cancelAfterEvent: cancelAfterEvent)
        }.value
        statusMessage = outcome
    }

    func runModelPackageProbe() async {
        guard !isRunning, UIApplication.shared.applicationState == .active else { return }
        let arguments = ProcessInfo.processInfo.arguments
        guard arguments.count >= 3, let runID = UUID(uuidString: arguments[arguments.count - 2]) else {
            statusMessage = "Supply one experiment UUID before --probe-model-package"
            return
        }
        isRunning = true
        defer { isRunning = false }
        statusMessage = "Running ModelPackage probe (\(runID.uuidString))"
        let root = URL.documentsDirectory.appendingPathComponent("model-package-\(runID.uuidString)", isDirectory: true)
        let shapeAssets = URL.documentsDirectory.appendingPathComponent("shape-assets", isDirectory: true)
        let outcome = await Task.detached(priority: .userInitiated) {
            ModelPackageDeviceRun.execute(root: root, shapeAssetsDir: shapeAssets)
        }.value
        statusMessage = outcome
    }

    func runPaintValidation(_ mode: PaintValidationMode, testStop: PaintStopTest? = nil) async {
        guard !isRunning, UIApplication.shared.applicationState == .active else { return }
        let stop = ShapeAlphaStop()
        paintStop = stop
        isRunning = true
        let previousIdleTimer = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        defer {
            UIApplication.shared.isIdleTimerDisabled = previousIdleTimer
            paintStop = nil
            isRunning = false
        }
        let arguments = ProcessInfo.processInfo.arguments
        guard let runIDs = PaintValidationRun.runIDs(arguments: arguments, mode: mode, testStop: testStop) else {
            statusMessage = "Supply one experiment UUID or three distinct UUIDs for a Paint series"
            return
        }
        let stage = mode.rawValue
        statusMessage = runIDs.count == 1 ? "Running Paint validation" : "Running three consecutive Paint generations"
        let task = Task.detached(priority: .userInitiated) { [weak self] in
            do {
                return try PaintValidationRun.run(ids: runIDs, in: .documentsDirectory, mode: mode,
                                                  stop: stop, testStop: testStop) { [weak self] test in
                    guard let self, self.paintStop === stop else { return }
                    switch test {
                    case .cancel: self.cancelPaintValidation(injected: true)
                    case .warning:
                        NotificationCenter.default.post(name: UIApplication.didReceiveMemoryWarningNotification,
                                                        object: stop)
                    }
                }
            } catch {
                NSLog("Paint validation: %@", String(describing: error))
                return false
            }
        }
        let success = await withTaskCancellationHandler {
            await task.value
        } onCancel: {
            stop.request(.userCancelled)
        }
        record(success ? "\(stage)_complete" : "\(stage)_failed")
        statusMessage = success ? "Paint validation finished" : "Paint validation stopped"
    }

    /// Steps CPU or Metal shared buffer allocation in `stepMiB` increments until
    /// either `maxProbeMiB` is reached, `os_proc_available_memory() < safetyReserveMiB`,
    /// or a memory warning arrives.
    func runSteppedAllocation(
        mode: String, // "cpu" or "metal_shared" or "metal_private"
        stepMiB: Int = 128,
        maxProbeMiB: Int = 10240,
        safetyReserveMiB: Double = 768.0,
        intentionallyReachJetsam: Bool = false
    ) async {
        guard !isRunning else { return }
        isRunning = true
        sawMemoryWarning = false
        statusMessage = "Running \(mode) probe..."
        record("start_\(mode)")

        let chunkSize = stepMiB * 1024 * 1024
        var totalMiB = 0

        while totalMiB < maxProbeMiB {
            let avail = MemoryProbeTelemetry.osProcAvailableMiB()
            let thermal = ProcessInfo.processInfo.thermalState
            let normalSafetyStop = !intentionallyReachJetsam &&
                (sawMemoryWarning || avail < safetyReserveMiB + Double(stepMiB))
            let thermalStop = intentionallyReachJetsam && thermal == .critical
            if Task.isCancelled || normalSafetyStop || thermalStop {
                statusMessage = "Safety stop (\(mode)): avail=\(Int(avail)) MiB, warning=\(sawMemoryWarning)"
                record("safety_stop_\(mode)_\(totalMiB)MiB")
                break
            }

            if mode == "cpu" {
                if intentionallyReachJetsam {
                    record("attempt_cpu_\(totalMiB + stepMiB)MiB")
                }
                var data = Data(count: chunkSize)
                // Touch every 4KB page so pages become dirty/resident (matches real weights/activations).
                data.withUnsafeMutableBytes { raw in
                    guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                    for offset in stride(from: 0, to: chunkSize, by: 4096) {
                        ptr[offset] = 1
                    }
                }
                cpuChunks.append(data)
            } else if let device {
                let opts: MTLResourceOptions = (mode == "metal_private") ? .storageModePrivate : .storageModeShared
                guard let buf = device.makeBuffer(length: chunkSize, options: opts) else {
                    record("metal_alloc_failed_\(mode)_\(totalMiB)MiB")
                    statusMessage = "Metal allocation returned nil at \(totalMiB) MiB"
                    break
                }
                if opts == .storageModeShared {
                    let ptr = buf.contents().assumingMemoryBound(to: UInt8.self)
                    for offset in stride(from: 0, to: chunkSize, by: 4096) {
                        ptr[offset] = 1
                    }
                } else {
                    guard let cmd = commandQueue?.makeCommandBuffer(),
                          let blit = cmd.makeBlitCommandEncoder() else {
                        record("metal_blit_unavailable")
                        break
                    }
                    // Fault private GPU memory into backing store.
                    blit.fill(buffer: buf, range: 0..<chunkSize, value: 1)
                    blit.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                    guard cmd.status == .completed else {
                        record("metal_blit_failed")
                        break
                    }
                }
                metalChunks.append(buf)
            } else {
                record("metal_device_unavailable")
                break
            }

            totalMiB += stepMiB
            record("alloc_\(mode)_\(totalMiB)MiB")
            try? await Task.sleep(nanoseconds: 150_000_000) // 150 ms settle window
        }

        // Release and verify whether phys_footprint drops back down.
        record("pre_release_\(mode)")
        cpuChunks.removeAll(keepingCapacity: false)
        metalChunks.removeAll(keepingCapacity: false)
        try? await Task.sleep(nanoseconds: 500_000_000)
        record("post_release_\(mode)")
        if !intentionallyReachJetsam {
            try? await Task.sleep(nanoseconds: 2_000_000_000)
            record("post_release_settled_\(mode)")
        }
        statusMessage = "Finished \(mode) at \(totalMiB) MiB of probe allocations"
        isRunning = false
    }

    func runJetsamProbe() async {
        let thermal = ProcessInfo.processInfo.thermalState
        guard thermal != .critical,
              MemoryProbeTelemetry.osProcAvailableMiB() >= 1024 else {
            record("jetsam_probe_unavailable")
            return
        }
        record("jetsam_probe_start")
        let available = Int(MemoryProbeTelemetry.osProcAvailableMiB())
        let maximum = min(available + 256, Int(MemoryProbeTelemetry.physicalMemoryMiB() * 0.75))
        await runSteppedAllocation(mode: "cpu", stepMiB: 64, maxProbeMiB: maximum,
                                   intentionallyReachJetsam: true)
        record("jetsam_probe_survived")
    }

    func runMLXCacheProbe() async {
        guard !isRunning else { return }
        isRunning = true
        sawMemoryWarning = false
        defer { isRunning = false }
        guard device != nil, MemoryProbeTelemetry.osProcAvailableMiB() >= 1024 else {
            record("mlx_cache_probe_unavailable")
            return
        }
        statusMessage = "Measuring MLX release"
        Memory.clearCache()
        record("mlx_cache_before")
        allocateMLXSample()
        Stream.gpu.synchronize()
        try? await Task.sleep(nanoseconds: 500_000_000)
        record("mlx_array_released")
        Memory.clearCache()
        try? await Task.sleep(nanoseconds: 500_000_000)
        record("mlx_cache_cleared")
        statusMessage = "MLX cache probe complete"
    }

    @inline(never)
    private func allocateMLXSample() {
        let array = MLXArray.ones([8192, 8192], dtype: .float16, stream: .gpu)
        eval(array)
        withExtendedLifetime(array) { record("mlx_array_live") }
    }

    func runMLXThermalProbe() async {
        guard !isRunning else { return }
        isRunning = true
        sawMemoryWarning = false
        defer { isRunning = false }
        guard device != nil, MemoryProbeTelemetry.osProcAvailableMiB() >= 1024 else {
            record("mlx_thermal_probe_unavailable")
            return
        }
        statusMessage = "Running FP16 GPU test"
        let start = ProcessInfo.processInfo.systemUptime
        var lastSample = start
        var count = 0
        var satisfiedDuration = false
        do {
            let lhs = MLXArray.ones([4096, 4096], dtype: .float16, stream: .gpu)
            let rhs = MLXArray.ones([4096, 4096], dtype: .float16, stream: .gpu)
            eval(lhs, rhs)
            record("mlx_thermal_started", elapsed: 0, iterations: 0)
            while !Task.isCancelled && !sawMemoryWarning &&
                    ProcessInfo.processInfo.thermalState != .critical &&
                    MemoryProbeTelemetry.osProcAvailableMiB() >= 768 {
                let product = matmul(lhs, rhs, stream: .gpu)
                eval(product)
                count += 1
                let now = ProcessInfo.processInfo.systemUptime
                if now - lastSample >= 1 {
                    record("mlx_thermal_sample", elapsed: now - start, iterations: count)
                    lastSample = now
                }
                if now - start >= 120 {
                    satisfiedDuration = true
                    break
                }
                await Task.yield()
            }
        }
        Memory.clearCache()
        record(satisfiedDuration ? "mlx_thermal_complete" : "mlx_thermal_stopped",
               elapsed: ProcessInfo.processInfo.systemUptime - start, iterations: count)
        statusMessage = satisfiedDuration ? "GPU test complete" : "GPU test stopped"
    }

    func exportJSON() -> URL? {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? enc.encode(snapshots) else { return nil }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("memory_probe_report.json")
        try? data.write(to: url)
        return url
    }
}

enum PaintValidationMode: String, Sendable {
    case bake = "paint-bake"
    case trajectory = "paint-trajectory"
    case frozenStep = "paint-frozen-step"
    case conv1 = "paint-conv1-frozen"
    case spatialProjIn = "paint-spatial-proj-in-frozen"
    case selfAttentionOutput = "paint-self-attention-output-frozen"
    case engine = "paint-engine"

    var isolatedOperator: Bool { self == .conv1 || self == .spatialProjIn || self == .selfAttentionOutput }
}

enum PaintStopTest: String, Sendable {
    case cancel
    case warning

    static let prefix = "--probe-paint-engine-test-"
    var argument: String { Self.prefix + rawValue }
}

private enum ModelPackageDeviceRun {
    static func execute(root: URL, shapeAssetsDir: URL) -> String {
        let fm = FileManager.default
        let start = ProcessInfo.processInfo.systemUptime
        let device = MTLCreateSystemDefaultDevice()
        let encoder = JSONEncoder()
        let receiptURL = root.appendingPathComponent("receipt.json")
        let logURL = root.appendingPathComponent("telemetry.jsonl")
        guard !fm.fileExists(atPath: receiptURL.path) else {
            return "ModelPackage refused to overwrite existing run"
        }
        try? fm.createDirectory(at: root, withIntermediateDirectories: true)
        try? Data().write(to: logURL, options: .withoutOverwriting)
        let log = try? FileHandle(forWritingTo: logURL)
        defer { try? log?.close() }
        func record(_ label: String) {
            guard let log else { return }
            let snapshot = MemoryProbeTelemetry.capture(
                label: label, device: device, cpuAllocatedBytes: 0, metalAllocatedBytes: 0,
                warningFlag: false, elapsedSeconds: ProcessInfo.processInfo.systemUptime - start,
                iterations: nil, rasterizerFixture: nil)
            if var data = try? encoder.encode(snapshot) {
                data.append(0x0a)
                try? log.write(contentsOf: data)
                try? log.synchronize()
            }
        }
        var checks: [String: Any] = [:]
        var status = "success"
        var reason = "completed"
        do {
            record("model_pkg_start")
            let work = root.appendingPathComponent("sandbox", isDirectory: true)
            try fm.createDirectory(at: work, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: work) }

            let v1 = Data("ios-model-v1-payload".utf8)
            let v2 = Data("ios-model-v2-payload-upgraded".utf8)
            let v1URL = work.appendingPathComponent("v1.part")
            let v2URL = work.appendingPathComponent("v2.part")
            let dstURL = work.appendingPathComponent("model.safetensors")
            let bakURL = work.appendingPathComponent("model.safetensors.prev")
            try v1.write(to: v1URL)
            try v2.write(to: v2URL)
            let h1 = try ModelPackageManager.sha256Hex(of: v1URL)
            let h2 = try ModelPackageManager.sha256Hex(of: v2URL)
            let a1 = ModelPackageManifest.Artifact(id: "m", stage: "shape.dit", filename: "model.safetensors", bytes: Int64(v1.count), sha256: h1)
            let a2 = ModelPackageManifest.Artifact(id: "m", stage: "shape.dit", filename: "model.safetensors", bytes: Int64(v2.count), sha256: h2)
            let manifest = ModelPackageManifest(
                manifestVersion: "1.0", runtimeMinVersion: "0.1.0", modelFamily: "hunyuan3d-2.1",
                modelVersion: "0b946776", licenseId: "Tencent-Hunyuan-3D-2.1-Community",
                restrictedTerritories: ["EU", "GB", "KR"], profiles: ["phone-balanced-12g"], artifacts: [a1]
            )
            try ModelPackageManager.validateManifest(manifest)
            checks["manifest_valid"] = true

            var euBlocked = false
            do { try ModelPackageManager.checkTerritory(manifest: manifest, regionCode: "EU") }
            catch ModelPackageError.restrictedTerritory("EU") { euBlocked = true }
            try ModelPackageManager.checkTerritory(manifest: manifest, regionCode: "US")
            checks["territory_eu_blocked_us_allowed"] = euBlocked

            let avail = try ModelPackageManager.checkDiskSpace(packageBytes: 1024, at: work, multiplier: 1.5)
            var hugeRejected = false
            do { _ = try ModelPackageManager.checkDiskSpace(packageBytes: Int64.max / 2, at: work, multiplier: 1.5) }
            catch ModelPackageError.insufficientDiskSpace { hugeRejected = true }
            checks["disk_available_bytes"] = avail
            checks["disk_huge_rejected"] = hugeRejected

            try ModelPackageManager.commitStagedFile(partURL: v1URL, destinationURL: dstURL, expected: a1)
            let badPart = work.appendingPathComponent("bad.part")
            try Data("bad".utf8).write(to: badPart)
            var badRejected = false
            do { try ModelPackageManager.commitStagedFile(partURL: badPart, destinationURL: dstURL, expected: a2, previousBackupURL: bakURL) }
            catch ModelPackageError.byteSizeMismatch { badRejected = true }
            let afterBad = try ModelPackageManager.sha256Hex(of: dstURL)
            checks["corrupt_part_rejected_v1_preserved"] = badRejected && (afterBad == h1)

            try ModelPackageManager.commitStagedFile(partURL: v2URL, destinationURL: dstURL, expected: a2, previousBackupURL: bakURL)
            let h2Installed = try ModelPackageManager.sha256Hex(of: dstURL)
            try ModelPackageManager.rollback(destinationURL: dstURL, previousBackupURL: bakURL, expected: a1)
            let h1Restored = try ModelPackageManager.sha256Hex(of: dstURL)
            checks["atomic_upgrade_and_rollback_ok"] = (h2Installed == h2) && (h1Restored == h1)

            let linkURL = work.appendingPathComponent("link.safetensors")
            try fm.createSymbolicLink(at: linkURL, withDestinationURL: dstURL)
            var symlinkRejected = false
            do { try ModelPackageManager.verifyArtifact(at: linkURL, expected: a1) }
            catch ModelPackageError.missingOrNonRegularFile { symlinkRejected = true }
            checks["symlink_rejected"] = symlinkRejected

            let ditURL = shapeAssetsDir.appendingPathComponent("shape-dit-q8-blocks-only.safetensors")
            let expectedDit = ModelPackageManifest.Artifact(
                id: "shape-dit-q8-blocks",
                stage: "shape.dit",
                filename: "shape-dit-q8-blocks-only.safetensors",
                bytes: 3_274_439_513,
                sha256: "c69d36557a7c9dcb43332c1db40e28cc04b2e24a4ed2aef2b6905eaa66c0a070"
            )
            record("stream_hash_start")
            let hashStart = ProcessInfo.processInfo.systemUptime
            let actualBytes = Int64((try ditURL.resourceValues(forKeys: [.fileSizeKey])).fileSize ?? -1)
            let actualSHA = try ModelPackageManager.sha256Hex(of: ditURL)
            let hashElapsed = ProcessInfo.processInfo.systemUptime - hashStart
            record("stream_hash_end")
            checks["real_dit_bytes"] = actualBytes
            checks["real_dit_bytes_match"] = (actualBytes == expectedDit.bytes)
            checks["real_dit_sha256"] = actualSHA
            checks["real_dit_sha256_match"] = (actualSHA == expectedDit.sha256)
            checks["real_dit_hash_seconds"] = hashElapsed
            if actualBytes != expectedDit.bytes || actualSHA != expectedDit.sha256 {
                status = "failed"
                reason = "real_dit_verification_failed"
            }
        } catch {
            status = "failed"
            reason = "\(error)"
        }
        record("model_pkg_end")
        let receipt: [String: Any] = [
            "status": status,
            "reason": reason,
            "elapsedSeconds": ProcessInfo.processInfo.systemUptime - start,
            "checks": checks,
        ]
        if let json = try? JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys]) {
            try? json.write(to: receiptURL, options: .atomic)
        }
        return "ModelPackage \(status): \(reason)"
    }
}

private enum OfflinePipelineDeviceRun {
    static func execute(root: URL, stop: ShapeAlphaStop, stopBeforePaint: Bool, cancelAfterEvent: String? = nil) -> String {
        let logURL = root.appendingPathComponent("telemetry.jsonl")
        let receiptURL = root.appendingPathComponent("receipt.json")
        let fixture = root.appendingPathComponent("fixture", isDirectory: true)
        let output = root.appendingPathComponent("output", isDirectory: true)
        let start = ProcessInfo.processInfo.systemUptime
        let device = MTLCreateSystemDefaultDevice()
        let encoder = JSONEncoder()
        let oldCacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 64 * 1024 * 1024
        Memory.peakMemory = 0
        defer {
            Memory.clearCache()
            Memory.cacheLimit = oldCacheLimit
        }
        guard !FileManager.default.fileExists(atPath: receiptURL.path),
              !FileManager.default.fileExists(atPath: output.path) else {
            return "OfflinePipeline refused to overwrite existing run"
        }
        let log: FileHandle
        do {
            try Data().write(to: logURL, options: .withoutOverwriting)
            log = try FileHandle(forWritingTo: logURL)
        } catch {
            return "OfflinePipeline log error: \(error)"
        }
        defer { try? log.close() }
        func record(_ label: String, validate: Bool) throws {
            let snapshot = MemoryProbeTelemetry.capture(
                label: label, device: device, cpuAllocatedBytes: 0, metalAllocatedBytes: 0,
                warningFlag: stop.didReceiveMemoryWarning,
                elapsedSeconds: ProcessInfo.processInfo.systemUptime - start,
                iterations: nil, rasterizerFixture: nil)
            var data = try encoder.encode(snapshot)
            data.append(0x0a)
            try log.write(contentsOf: data)
            try log.synchronize()
            if validate {
                if snapshot.osProcAvailableMiB < 512 {
                    stop.request(.lowMemory)
                }
                if label == "uv_unwrap_end", snapshot.osProcAvailableMiB < 3500 {
                    stop.request(.lowMemory)
                }
                if let cancelAfterEvent, label == cancelAfterEvent {
                    stop.request(.userCancelled, injected: true)
                }
                try stop.check(availableMiB: snapshot.osProcAvailableMiB, thermalState: snapshot.thermalState)
            }
        }
        var status = "success"
        var reason = "completed"
        do {
            try record("offline_preflight", validate: true)
            try OfflinePipelineFixture.run(
                foreground: fixture.appendingPathComponent("foreground.png"),
                referenceRGBFile: fixture.appendingPathComponent("reference.rgb8"),
                initialLatentsFile: fixture.appendingPathComponent("initial.safetensors"),
                manifestURL: fixture.appendingPathComponent("manifest.json"),
                outputDir: output,
                stopBeforePaint: stopBeforePaint,
                progress: { event in try record(event, validate: true) }
            )
            if stopBeforePaint { reason = "stopped_before_paint" }
        } catch let stopReason as ShapeAlphaStop.Reason {
            status = "stopped"
            reason = stopReason.rawValue
        } catch {
            status = "failed"
            reason = "\(error)"
        }
        Memory.clearCache()
        try? record("released", validate: false)
        let receipt: [String: Any] = [
            "status": status,
            "reason": reason,
            "stopBeforePaintRequested": stopBeforePaint,
            "cancelAfterEvent": cancelAfterEvent ?? "",
            "elapsedSeconds": ProcessInfo.processInfo.systemUptime - start,
        ]
        if let json = try? JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys]) {
            try? json.write(to: receiptURL, options: .atomic)
        }
        return "OfflinePipeline \(status): \(reason)"
    }
}

private enum PaintValidationRun {
    private struct FrozenStep: Decodable {
        let step: Int
        let traceFirstResNet: Bool
        let traceFirstSpatial: Bool?
        let traceSpatialProjInAll: Bool?
        let traceFirstSpatialTransformerBranch: Int?
        let traceFirstReferenceMultiview: Bool?
        let substituteFirstSpatialProjIn: Bool?
        let substituteFirstSelfAttentionQKV: Bool?
        let substituteFirstReferenceMultiviewDeltas: Bool?

        static func read(from input: URL) throws -> Self {
            let options = try JSONDecoder().decode(Self.self,
                from: Data(contentsOf: input.appendingPathComponent("frozen-step.json")))
            guard (0..<15).contains(options.step) else {
                throw RuntimeError.invalidInput("Expected Paint frozen step index from 0 to 14")
            }
            guard !options.traceFirstResNet || options.traceFirstSpatial != true else {
                throw RuntimeError.invalidInput("Select only one Paint frozen step trace")
            }
            guard !(options.traceFirstResNet && options.traceSpatialProjInAll == true),
                  !(options.traceFirstSpatial == true && options.traceSpatialProjInAll == true) else {
                throw RuntimeError.invalidInput("Select only one Paint frozen step trace")
            }
            guard options.substituteFirstSpatialProjIn != true || options.traceSpatialProjInAll == true else {
                throw RuntimeError.invalidInput("Paint proj_in substitution requires all three projection traces")
            }
            if let branch = options.traceFirstSpatialTransformerBranch {
                guard (0..<3).contains(branch), options.traceSpatialProjInAll == true,
                      options.substituteFirstSpatialProjIn == true else {
                    throw RuntimeError.invalidInput("Paint Transformer tracing requires one branch (0...2), all projection traces, and a proj_in donor")
                }
            }
            guard options.traceFirstReferenceMultiview != true || options.traceFirstSpatialTransformerBranch != nil else {
                throw RuntimeError.invalidInput("Paint Reference/Multiview tracing requires a selected Transformer trace branch")
            }
            guard options.substituteFirstSelfAttentionQKV != true || options.traceFirstSpatialTransformerBranch != nil else {
                throw RuntimeError.invalidInput("Paint Q/K/V substitution requires a selected Transformer trace branch")
            }
            guard options.substituteFirstReferenceMultiviewDeltas != true || options.traceFirstReferenceMultiview == true else {
                throw RuntimeError.invalidInput("Paint Reference/Multiview substitution requires Reference/Multiview tracing")
            }
            return options
        }
    }

    static func runIDs(arguments: [String], mode: PaintValidationMode, testStop: PaintStopTest? = nil) -> [UUID]? {
        if let testStop {
            guard mode == .engine, arguments.count == 3, arguments[2] == testStop.argument,
                  let id = UUID(uuidString: arguments[1]) else { return nil }
            return [id]
        }
        guard !arguments.dropFirst().contains(where: { $0.hasPrefix(PaintStopTest.prefix) }) else { return nil }
        if arguments.last == "--probe-paint-engine-series" {
            guard mode == .engine, arguments.count == 5 else { return nil }
            let ids = arguments.dropFirst().dropLast().compactMap(UUID.init(uuidString:))
            return Set(ids).count == 3 ? ids : nil
        }
        if mode == .frozenStep || mode.isolatedOperator {
            guard arguments.count == 3, arguments.last == "--probe-\(mode.rawValue)" else { return nil }
        }
        guard arguments.count >= 3, let id = UUID(uuidString: arguments[arguments.count - 2]) else { return nil }
        return [id]
    }

    static func run(ids: [UUID], in directory: URL, mode: PaintValidationMode, stop: ShapeAlphaStop,
                    testStop: PaintStopTest?, inject: @escaping @MainActor @Sendable (PaintStopTest) -> Void) throws -> Bool {
        let seriesID = UUID()
        for (index, id) in ids.enumerated() {
            let root = directory.appendingPathComponent("\(mode.rawValue)-\(id.uuidString)", isDirectory: true)
            let context: [String: Any]
            if mode == .frozenStep || mode.isolatedOperator {
                context = ["runID": id.uuidString]
            } else if ids.count > 1 {
                context = [
                    "seriesID": seriesID.uuidString, "runID": id.uuidString,
                    "pid": ProcessInfo.processInfo.processIdentifier, "round": index + 1, "count": ids.count,
                ]
            } else {
                context = [:]
            }
            // Drain each generation's temporary objects before sampling the next preflight.
            let completed = try autoreleasepool {
                try run(root: root, mode: mode, stop: stop, context: context, testStop: testStop, inject: inject)
            }
            if !completed { return false }
        }
        return true
    }

    private static func run(root: URL, mode: PaintValidationMode, stop: ShapeAlphaStop,
                            context: [String: Any], testStop: PaintStopTest?,
                            inject: @escaping @MainActor @Sendable (PaintStopTest) -> Void) throws -> Bool {
        if mode == .engine || mode == .frozenStep || mode.isolatedOperator {
            guard try root.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false else {
                throw CocoaError(.fileReadInvalidFileName)
            }
        }
        let receiptURL = root.appendingPathComponent("receipt.json")
        let output = root.appendingPathComponent("output", isDirectory: true)
        let staging = root.appendingPathComponent(UUID().uuidString, isDirectory: true)
        guard !FileManager.default.fileExists(atPath: receiptURL.path),
              !FileManager.default.fileExists(atPath: output.path) else {
            throw CocoaError(.fileWriteFileExists)
        }
        let logURL = root.appendingPathComponent("telemetry.jsonl")
        try Data().write(to: logURL, options: .withoutOverwriting)
        let log = try FileHandle(forWritingTo: logURL)
        let encoder = JSONEncoder()
        let io = DispatchQueue(label: "PaintValidation.telemetry")
        let start = ProcessInfo.processInfo.systemUptime
        let device = MTLCreateSystemDefaultDevice()
        let oldCacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 64 * 1024 * 1024
        Memory.peakMemory = 0
        // Only accessed on the telemetry queue until the timer is drained.
        var samplingError: Error?

        func record(_ label: String, validate: Bool) throws {
            let snapshot = MemoryProbeTelemetry.capture(
                label: label, device: device, cpuAllocatedBytes: 0, metalAllocatedBytes: 0,
                warningFlag: stop.didReceiveMemoryWarning, elapsedSeconds: ProcessInfo.processInfo.systemUptime - start,
                iterations: nil, rasterizerFixture: nil)
            guard snapshot.physFootprintMiB > 0 else { throw CocoaError(.fileReadUnknown) }
            var data = try encoder.encode(snapshot)
            data.append(0x0a)
            try log.write(contentsOf: data)
            if validate {
                try log.synchronize()
                if mode != .bake && (snapshot.osProcAvailableMiB < 512 ||
                    (!mode.isolatedOperator && label == "paint_preflight" && snapshot.osProcAvailableMiB < 5500)) {
                    stop.request(.lowMemory)
                }
                try stop.check(availableMiB: snapshot.osProcAvailableMiB, thermalState: snapshot.thermalState)
            }
        }

        func progress(_ event: String) throws {
            try io.sync {
                if let samplingError { throw samplingError }
                try record(event, validate: true)
            }
            if event == "denoise_start", let testStop {
                try io.sync { try record("test_request_\(testStop.rawValue)", validate: true) }
                Task { @MainActor in inject(testStop) }
            }
            // A diagnostic must never publish a generation if the requested stop is missed.
            if testStop != nil, event == "step_0_branch_0_end" || event == "output_saved" {
                throw RuntimeError.invalidInput("Paint test stop was not observed during the first branch")
            }
        }
        let sampler = DispatchSource.makeTimerSource(queue: io)
        sampler.schedule(deadline: .now(), repeating: .milliseconds(50), leeway: .milliseconds(5))
        sampler.setEventHandler {
            guard samplingError == nil else { return }
            do {
                try record("sample", validate: false)
            } catch {
                samplingError = error
            }
        }
        sampler.resume()
        defer {
            try? FileManager.default.removeItem(at: staging)
            try? log.close()
            Memory.clearCache()
            Memory.cacheLimit = oldCacheLimit
        }
        var frozenStep: FrozenStep?
        var selfAttentionQKVDonorSHA256: String?
        var referenceMultiviewDeltasDonorSHA256: String?
        let outcome = Result {
            try progress("paint_preflight")
            let input = root.appendingPathComponent("fixture", isDirectory: true)
            switch mode {
            case .bake:
                try PaintBakeFixture.run(input: input, output: staging, progress: progress)
            case .engine:
                try validateFixtureRoot(input)
                try PaintEngineFixture.run(input: input, assets: input.appendingPathComponent("assets.json"),
                                           output: staging, assetRoot: .documentsDirectory,
                                           captureTrajectory: true, progress: progress)
            case .trajectory:
                try replayDenoising(input: input, output: staging, progress: progress)
            case .frozenStep:
                try validateFixtureRoot(input)
                let options = try FrozenStep.read(from: input)
                frozenStep = options
                try replayDenoising(input: input, output: staging, frozenStep: options,
                                    recordSelfAttentionQKVDonorSHA256: { selfAttentionQKVDonorSHA256 = $0 },
                                    recordReferenceMultiviewDeltasDonorSHA256: { referenceMultiviewDeltasDonorSHA256 = $0 },
                                    progress: progress)
            case .conv1:
                try validateFixtureRoot(input)
                try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: false)
                try progress("conv1_start")
                try PaintConv1Fixture.run(input: input.appendingPathComponent("conv1.safetensors"),
                                          output: staging.appendingPathComponent("conv1.safetensors"))
                try progress("conv1_end")
            case .spatialProjIn:
                try validateFixtureRoot(input)
                try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: false)
                try progress("spatial_proj_in_start")
                try PaintOperatorFixture.runSpatialProjIn(input: input.appendingPathComponent("proj-in.safetensors"),
                                                          output: staging.appendingPathComponent("proj-in.safetensors"))
                try progress("spatial_proj_in_end")
            case .selfAttentionOutput:
                try validateFixtureRoot(input)
                try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: false)
                try progress("self_attention_output_start")
                let name = "self-attention-output.safetensors"
                try PaintOperatorFixture.runSelfAttentionOutput(input: input.appendingPathComponent(name),
                                                                output: staging.appendingPathComponent(name))
                try progress("self_attention_output_end")
            }
        }
        sampler.cancel()
        io.sync {}

        func finalize(status: String, reason: String) throws {
            try record("paint_\(status)", validate: false)
            Memory.clearCache()
            try record("released", validate: false)
            try log.synchronize()
            var fields = context
            fields["testStop"] = testStop?.rawValue
            if mode == .frozenStep {
                fields["frozenStep"] = frozenStep?.step
                fields["traceFirstResNet"] = frozenStep?.traceFirstResNet
                if frozenStep?.traceFirstSpatial == true { fields["traceFirstSpatial"] = true }
                if frozenStep?.traceSpatialProjInAll == true { fields["traceSpatialProjInAll"] = true }
                fields["traceFirstSpatialTransformerBranch"] = frozenStep?.traceFirstSpatialTransformerBranch
                if frozenStep?.traceFirstReferenceMultiview == true {
                    fields["traceFirstReferenceMultiview"] = true
                }
                fields["substituteFirstSpatialProjIn"] = frozenStep?.substituteFirstSpatialProjIn ?? false
                if frozenStep?.substituteFirstSelfAttentionQKV == true {
                    fields["substituteFirstSelfAttentionQKV"] = true
                    fields["selfAttentionQKVDonorSHA256"] = selfAttentionQKVDonorSHA256
                }
                if frozenStep?.substituteFirstReferenceMultiviewDeltas == true {
                    fields["substituteFirstReferenceMultiviewDeltas"] = true
                    fields["referenceMultiviewDeltasDonorSHA256"] = referenceMultiviewDeltasDonorSHA256
                }
            }
            if stop.firstRequestWasInjected { fields["injected"] = testStop?.rawValue }
            fields["status"] = status
            fields["reason"] = reason
            let receipt = try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])
            let temporary = root.appendingPathComponent(UUID().uuidString)
            try receipt.write(to: temporary, options: .withoutOverwriting)
            defer { try? FileManager.default.removeItem(at: temporary) }
            try FileManager.default.moveItem(at: temporary, to: receiptURL)
        }

        func fail(_ error: Error) throws {
            if let stop = error as? ShapeAlphaStop.Reason {
                try finalize(status: "stopped", reason: stop.rawValue)
            } else {
                try finalize(status: "failed", reason: String(describing: error))
            }
        }
        do {
            try outcome.get()
            try progress("output_saved")
            try FileManager.default.moveItem(at: staging, to: output)
        } catch {
            try fail(error)
            return false
        }
        return try ShapeRunPublication.finish(log: log, output: output) {
            try finalize(status: "success", reason: "completed")
        } recordFailure: { error in
            try fail(error)
        }
    }

    // Fixture inputs are read by fixed names at the fixture root.
    private static func validateFixtureRoot(_ input: URL) throws {
        guard try input.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false else {
            throw CocoaError(.fileReadInvalidFileName)
        }
        let files = try FileManager.default.contentsOfDirectory(
            at: input, includingPropertiesForKeys: [.isSymbolicLinkKey])
        for file in files {
            guard try file.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false else {
                throw CocoaError(.fileReadInvalidFileName)
            }
        }
    }

    private static func replayDenoising(input: URL, output: URL, frozenStep: FrozenStep? = nil,
                                        recordSelfAttentionQKVDonorSHA256: ((String) -> Void)? = nil,
                                        recordReferenceMultiviewDeltasDonorSHA256: ((String) -> Void)? = nil,
                                        progress: (String) throws -> Void) throws {
        let assets = try JSONDecoder().decode([String: String].self,
                                             from: Data(contentsOf: input.appendingPathComponent("assets.json")))
        let documents = URL.documentsDirectory.resolvingSymlinksInPath().path + "/"
        func asset(_ key: String) -> URL? {
            guard let path = assets[key], !path.isEmpty, !path.hasPrefix("/") else { return nil }
            let url = URL(fileURLWithPath: path, relativeTo: input).resolvingSymlinksInPath()
            return url.path.hasPrefix(documents) && FileManager.default.isReadableFile(atPath: url.path) ? url : nil
        }
        guard let weights = asset("inner_unet"), let scheduler = asset("scheduler") else {
            throw CocoaError(.fileReadCorruptFile, userInfo: [
                NSLocalizedDescriptionKey: "Paint denoising fixture requires inner_unet and scheduler assets",
            ])
        }
        let filename = frozenStep == nil ? "trajectory.safetensors" : "frozen-step.safetensors"
        let trajectory = frozenStep.map { _ in input.appendingPathComponent("frozen-trajectory.safetensors") }
        let donor: URL?
        if frozenStep?.substituteFirstSpatialProjIn == true {
            let candidate = input.appendingPathComponent("first-spatial-proj-in.safetensors")
            guard try candidate.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                throw RuntimeError.invalidInput("Expected a regular first spatial proj_in donor file")
            }
            donor = candidate
        } else {
            donor = nil
        }
        let qkvDonor: URL?
        if frozenStep?.substituteFirstSelfAttentionQKV == true {
            let candidate = input.appendingPathComponent("self-attention-qkv.safetensors")
            guard try candidate.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                throw RuntimeError.invalidInput("Expected a regular first self-attention Q/K/V donor file")
            }
            qkvDonor = candidate
        } else {
            qkvDonor = nil
        }
        let referenceMultiviewDeltasDonor: URL?
        if frozenStep?.substituteFirstReferenceMultiviewDeltas == true {
            let candidate = input.appendingPathComponent("reference-multiview-deltas.safetensors")
            guard try candidate.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                throw RuntimeError.invalidInput("Expected a regular first Reference/Multiview delta donor file")
            }
            referenceMultiviewDeltasDonor = candidate
        } else {
            referenceMultiviewDeltasDonor = nil
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: false)
        try PaintDenoisingFixture.run(input: input.appendingPathComponent("conditions.safetensors"),
                                      weights: weights, config: scheduler,
                                      output: output.appendingPathComponent(filename),
                                      mode: .sequentialStaged, frozenTrajectory: trajectory,
                                      frozenStep: frozenStep?.step,
                                      traceFirstResNet: frozenStep?.traceFirstResNet ?? false,
                                      traceFirstSpatial: frozenStep?.traceFirstSpatial ?? false,
                                      traceSpatialProjInAll: frozenStep?.traceSpatialProjInAll ?? false,
                                      traceFirstSpatialTransformerBranch: frozenStep?.traceFirstSpatialTransformerBranch,
                                      traceFirstReferenceMultiview: frozenStep?.traceFirstReferenceMultiview ?? false,
                                      substituteFirstSpatialProjIn: donor,
                                      substituteFirstSelfAttentionQKV: qkvDonor,
                                      recordSelfAttentionQKVDonorSHA256: recordSelfAttentionQKVDonorSHA256,
                                      substituteFirstReferenceMultiviewDeltas: referenceMultiviewDeltasDonor,
                                      recordReferenceMultiviewDeltasDonorSHA256: recordReferenceMultiviewDeltasDonorSHA256,
                                      progress: progress)
    }
}

private final class ShapeRunRecorder {
    private let runID = UUID()
    private let pid = getpid()
    private let started = ProcessInfo.processInfo.systemUptime
    private let device = MTLCreateSystemDefaultDevice()
    private let encoder = JSONEncoder()
    private var log: FileHandle?
    private var runDirectory: URL?
    private var phaseTimes: [String: Double] = [:]
    private var peakFootprintMiB: Double = 0
    private var inputSHA256: String?
    private var bundleManifestSHA256: String?
    private var binarySHA256: String?

    static func run(directory: URL, outputRoot: URL, systemVersion: String,
                    profile: ShapeAlphaProfile, stop: ShapeAlphaStop) throws -> Bool {
        let recorder = ShapeRunRecorder()
        try FileManager.default.createDirectory(at: outputRoot, withIntermediateDirectories: true)
        let previousLimit = Memory.cacheLimit
        Memory.cacheLimit = 64 * 1024 * 1024
        Memory.peakMemory = 0
        var restoredCache = false
        func restoreCache() {
            guard !restoredCache else { return }
            Memory.clearCache()
            Memory.cacheLimit = previousLimit
            restoredCache = true
        }
        defer { restoreCache() }
        let outcome = Result {
            try ShapeFixture.runAlpha(directory: directory, outputRoot: outputRoot, runID: recorder.runID,
                                      profile: profile,
                                      didReserve: { try recorder.openLog(directory: $0) },
                                      didValidate: { recorder.bundleManifestSHA256 = $0 }) { event in
                let snapshot = try recorder.sample(event)
                try stop.check(availableMiB: snapshot.osProcAvailableMiB, thermalState: snapshot.thermalState)
                if event == "validation" {
                    recorder.inputSHA256 = try Self.digest(directory.appendingPathComponent("foreground.png"))
                    if let executable = Bundle.main.executableURL {
                        recorder.binarySHA256 = try Self.digest(executable)
                    }
                }
            }
        }
        defer { try? recorder.log?.close() }
        guard let runDirectory = recorder.runDirectory else {
            _ = try outcome.get()
            throw CocoaError(.fileWriteUnknown)
        }

        func finalize(_ terminal: String, status: String, reason: String, output: URL? = nil) throws {
            let finished = try recorder.sample(terminal)
            restoreCache()
            _ = try recorder.sample("released")
            try recorder.writeReceipt(in: runDirectory, systemVersion: systemVersion, status: status,
                                      reason: reason, profile: profile, output: output,
                                      finished: finished.elapsedSeconds ?? 0)
        }
        switch outcome {
        case let .success(output):
            guard let log = recorder.log else { throw CocoaError(.fileWriteUnknown) }
            return try ShapeRunPublication.finish(log: log, output: output) {
                try finalize("shape_generation_complete", status: "success", reason: "completed", output: output)
            } recordFailure: { error in
                try finalize("shape_generation_failed", status: "failed", reason: "receipt publication: \(error)")
            }
        case let .failure(error):
            let stop = error as? ShapeAlphaStop.Reason
            try finalize("shape_generation_failed", status: stop == nil ? "failed" : "stopped",
                         reason: stop?.rawValue ?? String(describing: error))
            return false
        }
    }

    private func openLog(directory: URL) throws {
        let url = directory.appendingPathComponent("telemetry.jsonl")
        try Data().write(to: url, options: .withoutOverwriting)
        log = try FileHandle(forWritingTo: url)
        runDirectory = directory
    }

    @discardableResult
    private func sample(_ label: String) throws -> MemorySnapshot {
        let elapsed = ProcessInfo.processInfo.systemUptime - started
        let snapshot = MemoryProbeTelemetry.capture(
            label: label, device: device, cpuAllocatedBytes: 0, metalAllocatedBytes: 0,
            warningFlag: false, elapsedSeconds: elapsed, iterations: nil, rasterizerFixture: nil)
        let phases = ["validation", "conditioning", "denoising", "decoding", "surface", "export"]
        if phases.contains(label) { phaseTimes[label] = elapsed }
        if phaseTimes["conditioning"] != nil, label != "released" {
            peakFootprintMiB = max(peakFootprintMiB, snapshot.physFootprintMiB)
        }
        guard let log,
              var row = try JSONSerialization.jsonObject(with: encoder.encode(snapshot)) as? [String: Any] else {
            throw CocoaError(.fileWriteUnknown)
        }
        row["runID"] = runID.uuidString
        row["pid"] = pid
        var data = try JSONSerialization.data(withJSONObject: row, options: .sortedKeys)
        data.append(0x0a)
        try log.write(contentsOf: data)
        try log.synchronize()
        return snapshot
    }

    private func writeReceipt(in directory: URL, systemVersion: String, status: String, reason: String,
                              profile: ShapeAlphaProfile, output: URL?, finished: Double) throws {
        let timeline = phaseTimes.sorted { $0.value < $1.value }
        let ends = timeline.dropFirst().map(\.value) + [finished]
        let stageSeconds = Dictionary(uniqueKeysWithValues: zip(timeline, ends).map { ($0.key, $1 - $0.value) })
        var receipt: [String: Any] = [
            "runID": runID.uuidString, "pid": pid, "status": status, "reason": reason,
            "deviceModel": Self.hardwareModel(), "systemVersion": systemVersion,
            "settings": ["steps": 15, "resolution": profile.rawValue, "seed": 42],
            "requestedPolicy": profile.policy, "actualPolicy": profile.policy,
            "expertRows": ShapeFixture.alphaExpertRowsPolicy,
            "stageSeconds": stageSeconds, "peakFootprintMiB": peakFootprintMiB, "totalSeconds": finished,
        ]
        if let conditioning = phaseTimes["conditioning"], let validation = phaseTimes["validation"] {
            receipt["validationSeconds"] = conditioning - validation
            receipt["coreSeconds"] = finished - conditioning
        }
        receipt["inputSHA256"] = inputSHA256
        receipt["bundleManifestSHA256"] = bundleManifestSHA256
        receipt["binarySHA256"] = binarySHA256
        if let output { receipt["glbSHA256"] = try Self.digest(output) }
        let data = try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: directory.appendingPathComponent("receipt.json"), options: .atomic)
    }

    private static func digest(_ file: URL) throws -> String {
        let reader = try FileHandle(forReadingFrom: file)
        defer { try? reader.close() }
        var hash = SHA256()
        while let chunk = try reader.read(upToCount: 1024 * 1024), !chunk.isEmpty { hash.update(data: chunk) }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func hardwareModel() -> String {
        var info = utsname()
        guard uname(&info) == 0 else { return "unknown" }
        return withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }
}
