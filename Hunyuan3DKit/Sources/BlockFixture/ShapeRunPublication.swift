import Foundation

/// Finalizes a run that has published its geometry. The atomic receipt is the commit marker.
public enum ShapeRunPublication {
    public static func finish(
        log: FileHandle, output: URL, commit: () throws -> Void,
        recordFailure: (Error) throws -> Void
    ) throws -> Bool {
        let checkpoint = try log.offset()
        do {
            try commit()
            return true
        } catch {
            // A receipt write can fail after terminal telemetry reached disk.
            // Roll back both before recording the single failure and release.
            let removal = Result { try FileManager.default.removeItem(at: output) }
            try log.truncate(atOffset: checkpoint)
            try log.seek(toOffset: checkpoint)
            try removal.get()
            try recordFailure(error)
            return false
        }
    }
}
