import Foundation
import Metal
#if os(iOS) || os(visionOS)
import os
#endif

/// One opt-in FP16 replay. The reserve covers the rest of the streamed
/// workload with margin over its observed ~2.3 GiB peak on the test Mac.
final class PaintResidency {
    static let cacheLimit = 662 * 1024 * 1024
    static let reserve: UInt64 = 3 * 1024 * 1024 * 1024

    struct Snapshot {
        let recommended: UInt64
        let allocated: UInt64
        let processRemaining: UInt64?
        let thermal: ProcessInfo.ThermalState

        var headroom: UInt64 {
            let metal = recommended > allocated ? recommended - allocated : 0
            return min(metal, processRemaining ?? metal)
        }

        static func live(device: (any MTLDevice)?) -> Snapshot {
            #if os(iOS) || os(visionOS)
            let remaining: UInt64? = UInt64(os_proc_available_memory())
            #else
            let remaining: UInt64? = nil
            #endif
            return Snapshot(recommended: device?.recommendedMaxWorkingSetSize ?? 0,
                            allocated: UInt64(device?.currentAllocatedSize ?? 0),
                            processRemaining: remaining, thermal: ProcessInfo.processInfo.thermalState)
        }
    }

    private let sample: () -> Snapshot
    private var checks = 0
    private var minimumHeadroom = UInt64.max
    private var fallback: String?

    init(sample: @escaping () -> Snapshot) {
        self.sample = sample
    }

    func permits(additionalBytes: Int) -> Bool {
        let state = sample()
        checks += 1
        let available = state.headroom
        minimumHeadroom = min(minimumHeadroom, available)
        if state.thermal != .nominal && state.thermal != .fair {
            fallback = "thermal"
        } else if available < Self.reserve || available - Self.reserve < UInt64(additionalBytes) {
            fallback = "headroom"
        }
        return fallback == nil
    }

    func append(to row: inout [String: Any]) {
        row["inner_budget_checks"] = checks
        if checks > 0 { row["inner_min_headroom_bytes"] = minimumHeadroom }
        if let fallback { row["inner_fallback"] = fallback }
    }
}
