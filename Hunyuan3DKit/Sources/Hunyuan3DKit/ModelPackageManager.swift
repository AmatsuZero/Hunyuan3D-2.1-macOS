import CryptoKit
import Darwin
import Foundation

/// Schema and local installation/verification primitives for Hunyuan3DKit model packs (Issue #27 / Milestone #11).
/// Pure Foundation + CryptoKit; does not perform network downloads or modify existing files until integrity checks pass.
public struct ModelPackageManifest: Codable, Sendable, Equatable {
    public struct Artifact: Codable, Sendable, Equatable {
        public let id: String
        public let stage: String
        public let filename: String
        public let bytes: Int64
        public let sha256: String
        public let dependsOn: [String]

        public init(
            id: String,
            stage: String,
            filename: String,
            bytes: Int64,
            sha256: String,
            dependsOn: [String] = []
        ) {
            self.id = id
            self.stage = stage
            self.filename = filename
            self.bytes = bytes
            self.sha256 = sha256
            self.dependsOn = dependsOn
        }
    }

    public let manifestVersion: String
    public let runtimeMinVersion: String
    public let modelFamily: String
    public let modelVersion: String
    public let licenseId: String
    public let restrictedTerritories: [String]
    public let profiles: [String]
    public let artifacts: [Artifact]

    public init(
        manifestVersion: String,
        runtimeMinVersion: String,
        modelFamily: String,
        modelVersion: String,
        licenseId: String,
        restrictedTerritories: [String],
        profiles: [String],
        artifacts: [Artifact]
    ) {
        self.manifestVersion = manifestVersion
        self.runtimeMinVersion = runtimeMinVersion
        self.modelFamily = modelFamily
        self.modelVersion = modelVersion
        self.licenseId = licenseId
        self.restrictedTerritories = restrictedTerritories
        self.profiles = profiles
        self.artifacts = artifacts
    }
}

public enum ModelPackageError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidManifest(String)
    case restrictedTerritory(String)
    case insufficientDiskSpace(availableBytes: Int64, requiredBytes: Int64)
    case missingOrNonRegularFile(String)
    case byteSizeMismatch(expected: Int64, actual: Int64)
    case sha256Mismatch(expected: String, actual: String)
    case missingBackup(String)

    public var description: String {
        switch self {
        case let .invalidManifest(reason): return "invalid_manifest: \(reason)"
        case let .restrictedTerritory(code): return "restricted_territory: \(code)"
        case let .insufficientDiskSpace(available, required):
            return "insufficient_disk_space: available=\(available) required=\(required)"
        case let .missingOrNonRegularFile(path): return "missing_or_non_regular_file: \(path)"
        case let .byteSizeMismatch(expected, actual):
            return "byte_size_mismatch: expected=\(expected) actual=\(actual)"
        case let .sha256Mismatch(expected, actual):
            return "sha256_mismatch: expected=\(expected) actual=\(actual)"
        case let .missingBackup(path): return "missing_backup: \(path)"
        }
    }
}

public enum ModelPackageManager {
    private static let chunkSize = 1024 * 1024

    public static func validateManifest(_ manifest: ModelPackageManifest) throws {
        guard !manifest.manifestVersion.isEmpty else {
            throw ModelPackageError.invalidManifest("empty manifestVersion")
        }
        guard !manifest.runtimeMinVersion.isEmpty else {
            throw ModelPackageError.invalidManifest("empty runtimeMinVersion")
        }
        guard !manifest.modelFamily.isEmpty, !manifest.modelVersion.isEmpty else {
            throw ModelPackageError.invalidManifest("empty modelFamily or modelVersion")
        }
        guard !manifest.licenseId.isEmpty else {
            throw ModelPackageError.invalidManifest("empty licenseId")
        }
        guard !manifest.artifacts.isEmpty else {
            throw ModelPackageError.invalidManifest("manifest contains no artifacts")
        }

        var ids = Set<String>()
        var filenames = Set<String>()
        for artifact in manifest.artifacts {
            guard !artifact.id.isEmpty else {
                throw ModelPackageError.invalidManifest("empty artifact id")
            }
            guard ids.insert(artifact.id).inserted else {
                throw ModelPackageError.invalidManifest("duplicate artifact id: \(artifact.id)")
            }
            guard !artifact.stage.isEmpty else {
                throw ModelPackageError.invalidManifest("empty stage for \(artifact.id)")
            }
            guard !artifact.filename.isEmpty,
                  !artifact.filename.hasPrefix("/"),
                  !artifact.filename.contains("/"),
                  !artifact.filename.contains("\\"),
                  !artifact.filename.contains("\0"),
                  artifact.filename != ".",
                  artifact.filename != ".." else {
                throw ModelPackageError.invalidManifest("unsafe filename for \(artifact.id): \(artifact.filename)")
            }
            guard filenames.insert(artifact.filename).inserted else {
                throw ModelPackageError.invalidManifest("duplicate filename: \(artifact.filename)")
            }
            guard artifact.bytes > 0 else {
                throw ModelPackageError.invalidManifest("non-positive byte size for \(artifact.id)")
            }
            guard isLowercaseSHA256(artifact.sha256) else {
                throw ModelPackageError.invalidManifest("invalid sha256 for \(artifact.id)")
            }
        }
        for artifact in manifest.artifacts {
            for dep in artifact.dependsOn {
                guard dep != artifact.id else {
                    throw ModelPackageError.invalidManifest("self dependency for \(artifact.id)")
                }
                guard ids.contains(dep) else {
                    throw ModelPackageError.invalidManifest("missing dependency \(dep) for \(artifact.id)")
                }
            }
        }
    }

    public static func checkTerritory(manifest: ModelPackageManifest, regionCode: String?) throws {
        guard let raw = regionCode?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return
        }
        let upper = raw.uppercased()
        let restricted = Set(manifest.restrictedTerritories.map { $0.uppercased() })
        if restricted.contains(upper) {
            throw ModelPackageError.restrictedTerritory(upper)
        }
    }

    /// Requires `available >= ceil(packageBytes * multiplier)` (default `1.5x` per distribution policy).
    public static func checkDiskSpace(
        packageBytes: Int64,
        at directory: URL,
        multiplier: Double = 1.5
    ) throws -> Int64 {
        guard packageBytes > 0, multiplier >= 1.0 else {
            throw ModelPackageError.invalidManifest("invalid disk admission parameters")
        }
        let values = try directory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
        let available: Int64
        if let important = values.volumeAvailableCapacityForImportantUsage, important > 0 {
            available = important
        } else if let basic = values.volumeAvailableCapacity {
            available = Int64(basic)
        } else {
            available = 0
        }
        let required = Int64((Double(packageBytes) * multiplier).rounded(.up))
        guard available >= required else {
            throw ModelPackageError.insufficientDiskSpace(availableBytes: available, requiredBytes: required)
        }
        return available
    }

    /// Computes lowercase hex SHA-256 in constant memory (reused 1 MiB buffer, zero autoreleased `Data` chunks).
    public static func sha256Hex(of fileURL: URL) throws -> String {
        let values = try fileURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        guard values.isSymbolicLink == false, values.isRegularFile == true else {
            throw ModelPackageError.missingOrNonRegularFile(fileURL.path)
        }
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        var hasher = SHA256()
        var buffer = [UInt8](repeating: 0, count: chunkSize)
        let fd = handle.fileDescriptor
        while true {
            let count = buffer.withUnsafeMutableBytes { raw in
                Darwin.read(fd, raw.baseAddress, chunkSize)
            }
            if count == 0 { break }
            if count < 0 {
                if errno == EINTR { continue }
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            buffer.withUnsafeBytes { raw in
                hasher.update(bufferPointer: UnsafeRawBufferPointer(start: raw.baseAddress, count: count))
            }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public static func verifyArtifact(
        at fileURL: URL,
        expected: ModelPackageManifest.Artifact
    ) throws {
        guard isLowercaseSHA256(expected.sha256) else {
            throw ModelPackageError.invalidManifest("invalid expected sha256 for \(expected.id)")
        }
        let fm = FileManager.default
        guard fm.fileExists(atPath: fileURL.path) else {
            throw ModelPackageError.missingOrNonRegularFile(fileURL.path)
        }
        let values = try fileURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard values.isSymbolicLink == false, values.isRegularFile == true else {
            throw ModelPackageError.missingOrNonRegularFile(fileURL.path)
        }
        let actualBytes = Int64(values.fileSize ?? -1)
        guard actualBytes == expected.bytes else {
            throw ModelPackageError.byteSizeMismatch(expected: expected.bytes, actual: actualBytes)
        }
        let actualSHA = try sha256Hex(of: fileURL)
        guard actualSHA == expected.sha256 else {
            throw ModelPackageError.sha256Mismatch(expected: expected.sha256, actual: actualSHA)
        }
    }

    /// Verifies `partURL` before modifying `destinationURL`.
    /// When `destinationURL` already exists, moves it aside to `previousBackupURL` (replacing any prior backup)
    /// and promotes `partURL` into place; restores the backup automatically if promotion fails.
    public static func commitStagedFile(
        partURL: URL,
        destinationURL: URL,
        expected: ModelPackageManifest.Artifact,
        previousBackupURL: URL? = nil
    ) throws {
        try verifyArtifact(at: partURL, expected: expected)
        let fm = FileManager.default
        let hadExisting = fm.fileExists(atPath: destinationURL.path)
        var movedBackup = false
        if hadExisting {
            if let previousBackupURL {
                if fm.fileExists(atPath: previousBackupURL.path) {
                    try fm.removeItem(at: previousBackupURL)
                }
                try fm.moveItem(at: destinationURL, to: previousBackupURL)
                movedBackup = true
            } else {
                try fm.removeItem(at: destinationURL)
            }
        }
        do {
            try fm.moveItem(at: partURL, to: destinationURL)
        } catch {
            if movedBackup, let previousBackupURL, fm.fileExists(atPath: previousBackupURL.path) {
                try? fm.moveItem(at: previousBackupURL, to: destinationURL)
            }
            throw error
        }
    }

    /// Restores a previously backed-up artifact only after verifying its integrity.
    public static func rollback(
        destinationURL: URL,
        previousBackupURL: URL,
        expected: ModelPackageManifest.Artifact
    ) throws {
        guard FileManager.default.fileExists(atPath: previousBackupURL.path) else {
            throw ModelPackageError.missingBackup(previousBackupURL.path)
        }
        try verifyArtifact(at: previousBackupURL, expected: expected)
        let fm = FileManager.default
        if fm.fileExists(atPath: destinationURL.path) {
            try fm.removeItem(at: destinationURL)
        }
        try fm.moveItem(at: previousBackupURL, to: destinationURL)
    }

    private static func isLowercaseSHA256(_ value: String) -> Bool {
        guard value.count == 64 else { return false }
        return value.unicodeScalars.allSatisfy { scalar in
            (scalar.value >= 0x30 && scalar.value <= 0x39) || (scalar.value >= 0x61 && scalar.value <= 0x66)
        }
    }
}
