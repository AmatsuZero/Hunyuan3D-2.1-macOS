import Darwin
import BlockFixture
import Foundation
import Hunyuan3DKit
import Metal
import MLX

func report(_ event: String) throws {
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
    let row: [String: Any] = [
        "event": event, "returned_count": count, "phys_footprint_bytes": info.phys_footprint,
        "mlx_active_bytes": Memory.activeMemory, "mlx_cache_bytes": Memory.cacheMemory,
        "mlx_peak_bytes": Memory.peakMemory, "system_uptime_s": ProcessInfo.processInfo.systemUptime,
    ]
    var data = try JSONSerialization.data(withJSONObject: row, options: .sortedKeys)
    data.append(0x0A)
    try FileHandle.standardOutput.write(contentsOf: data)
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
let reportsMLX = command?.hasPrefix("--") == true
    && command != "--shape-bundle-validate" && command != "--shape-alpha-self-test"
    && command != "--shape-alpha-generation-self-test"
if reportsMLX {
    Memory.cacheLimit = 64 * 1024 * 1024
    Memory.peakMemory = 0
    try report("start")
}
switch command {
case "--shape-bundle-validate" where args.count == 3:
    runAlphaCommand {
        let bundle = try ShapeBundle.validate(at: URL(fileURLWithPath: args[2], isDirectory: true))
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
case "--shape-alpha" where args.count == 4:
    runAlphaCommand {
        _ = try ShapeFixture.runAlpha(directory: URL(fileURLWithPath: args[2], isDirectory: true),
                                     outputRoot: URL(fileURLWithPath: args[3], isDirectory: true),
                                     runID: UUID(), progress: report)
    }
case "--shape-alpha-parity" where args.count == 4:
    runAlphaCommand {
        try ShapeFixture.runAlphaParity(directory: URL(fileURLWithPath: args[2]),
                                         output: URL(fileURLWithPath: args[3]), progress: report)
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
case "--packed-block" where args.count == 4:
    try ShapeFixture.runBlock(directory: URL(fileURLWithPath: args[2]),
                              output: URL(fileURLWithPath: args[3]))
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
case _ where args.count == 3:
    guard let device = MTLCreateSystemDefaultDevice() else { throw RuntimeError.missingRasterizer }
    let library = try loadRasterizer(device: device)
    guard !library.functionNames.isEmpty else { throw RuntimeError.missingRasterizer }
    try BlockFixture.run(input: URL(fileURLWithPath: args[1]), output: URL(fileURLWithPath: args[2]))
    print("rasterizer functions \(library.functionNames.sorted())")
default:
    fatalError("usage: BlockParity --shape-bundle-validate BUNDLE or --shape-alpha-self-test FIXTURES or --shape-alpha-generation-self-test FIXTURES or BlockParity [--packed-block|--packed-prediction|--shape-condition|--shape-decode|--shape-vae-parity|--shape-generate|--shape-alpha|--shape-alpha-parity|--shape-surface-parity] INPUT OUTPUT")
}
if reportsMLX {
    try report("complete")
    Memory.clearCache()
    try report("released")
}
