import Foundation

/// Share the stop decision between the foreground host and the synchronous generation callbacks.
public final class ShapeAlphaStop: @unchecked Sendable {
    public enum Reason: String, Error, Sendable {
        case userCancelled
        case leftForeground
        case memoryWarning
        case lowMemory
        case criticalThermal
    }

    private let lock = NSLock()
    private var reason: Reason?
    private var memoryWarning = false

    public init() {}

    public func request(_ reason: Reason) {
        lock.withLock {
            if reason == .memoryWarning { memoryWarning = true }
            if self.reason == nil { self.reason = reason }
        }
    }

    public var didReceiveMemoryWarning: Bool {
        lock.withLock { memoryWarning }
    }

    public func check(availableMiB: Double, thermalState: String) throws {
        if thermalState == "critical" { request(.criticalThermal) }
        if availableMiB < 384 { request(.lowMemory) }
        if let reason = lock.withLock({ reason }) { throw reason }
    }
}
