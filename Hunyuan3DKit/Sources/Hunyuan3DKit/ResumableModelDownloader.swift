import Darwin
import Foundation

/// Resumable HTTP downloader for Hunyuan3DKit model packs (Issue #27 / Milestone #11).
/// Uses `HTTP Range: bytes=<offset>-` into a `.part` file, checks disk headroom (`1.5x`) before downloading,
/// and delegates integrity verification + atomic promotion/backup to `ModelPackageManager.commitStagedFile`.
public enum ResumableModelDownloader {
    public struct Outcome: Sendable, Equatable {
        public let resumedFromBytes: Int64
        public let downloadedBytes: Int64
        public let statusCode: Int
        public let finalURL: URL
    }

    public enum DownloadError: Error, Sendable, Equatable, CustomStringConvertible {
        case unexpectedHTTPStatus(Int)
        case invalidRangeResponse

        public var description: String {
            switch self {
            case let .unexpectedHTTPStatus(code): return "unexpected_http_status: \(code)"
            case .invalidRangeResponse: return "invalid_range_response"
            }
        }
    }

    public static func downloadAndCommit(
        from remoteURL: URL,
        partURL: URL,
        destinationURL: URL,
        expected: ModelPackageManifest.Artifact,
        previousBackupURL: URL? = nil,
        session: URLSession = .shared,
        multiplier: Double = 1.5
    ) async throws -> Outcome {
        let fm = FileManager.default
        let parent = destinationURL.deletingLastPathComponent()
        try fm.createDirectory(at: parent, withIntermediateDirectories: true)
        _ = try ModelPackageManager.checkDiskSpace(
            packageBytes: expected.bytes,
            at: parent,
            multiplier: multiplier
        )

        var existingBytes: Int64 = 0
        var existingInfo = stat()
        if Darwin.lstat(partURL.path, &existingInfo) == 0, (existingInfo.st_mode & S_IFMT) == S_IFREG {
            let size = Int64(existingInfo.st_size)
            if size > expected.bytes {
                try fm.removeItem(at: partURL)
            } else {
                existingBytes = size
            }
        }

        if existingBytes == expected.bytes {
            try ModelPackageManager.commitStagedFile(
                partURL: partURL,
                destinationURL: destinationURL,
                expected: expected,
                previousBackupURL: previousBackupURL
            )
            return Outcome(resumedFromBytes: existingBytes, downloadedBytes: 0, statusCode: 416, finalURL: destinationURL)
        }

        var request = URLRequest(url: remoteURL)
        request.httpMethod = "GET"
        if existingBytes > 0 {
            request.setValue("bytes=\(existingBytes)-", forHTTPHeaderField: "Range")
        }

        let (bytesStream, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw DownloadError.unexpectedHTTPStatus(-1)
        }

        let code = http.statusCode
        let appendMode: Bool
        let resumedFrom: Int64
        switch code {
        case 206:
            guard existingBytes > 0 else {
                throw DownloadError.invalidRangeResponse
            }
            appendMode = true
            resumedFrom = existingBytes
        case 200:
            appendMode = false
            resumedFrom = 0
        case 416:
            throw DownloadError.unexpectedHTTPStatus(416)
        default:
            throw DownloadError.unexpectedHTTPStatus(code)
        }

        let flags = appendMode ? (O_WRONLY | O_CREAT | O_APPEND) : (O_WRONLY | O_CREAT | O_TRUNC)
        let fd = Darwin.open(partURL.path, flags, S_IRUSR | S_IWUSR)
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { Darwin.close(fd) }

        var buffer = [UInt8]()
        buffer.reserveCapacity(64 * 1024)
        var written: Int64 = 0
        for try await byte in bytesStream {
            buffer.append(byte)
            if buffer.count >= 64 * 1024 {
                try writeAll(buffer, to: fd)
                written += Int64(buffer.count)
                buffer.removeAll(keepingCapacity: true)
            }
        }
        if !buffer.isEmpty {
            try writeAll(buffer, to: fd)
            written += Int64(buffer.count)
        }

        try ModelPackageManager.commitStagedFile(
            partURL: partURL,
            destinationURL: destinationURL,
            expected: expected,
            previousBackupURL: previousBackupURL
        )
        return Outcome(resumedFromBytes: resumedFrom, downloadedBytes: written, statusCode: code, finalURL: destinationURL)
    }

    private static func writeAll(_ bytes: [UInt8], to fd: Int32) throws {
        try bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var sent = 0
            while sent < raw.count {
                let n = Darwin.write(fd, base.advanced(by: sent), raw.count - sent)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                sent += n
            }
        }
    }
}
