import CoreGraphics
import CryptoKit
import Foundation
import Hunyuan3DKit
import ImageIO
import UniformTypeIdentifiers

extension ShapeAlphaFixture {
    package static func checkGeneration(in directory: URL) throws -> [String] {
        let files = FileManager.default
        try files.createDirectory(at: directory, withIntermediateDirectories: false)
        let settings = directory.appendingPathComponent("settings.json")
        try Data(#"{"steps":15,"resolution":32,"seed":42}"#.utf8).write(to: settings)
        _ = try ShapeAlphaRequest.readSettings(at: settings)
        var passed = ["validSettings"]
        for (label, steps, resolution, seed) in [
            ("steps", 14, 32, 42), ("resolution", 15, 33, 42), ("seed", 15, 32, 0),
        ] {
            try Data("{\"steps\":\(steps),\"resolution\":\(resolution),\"seed\":\(seed)}".utf8).write(to: settings)
            try reject(label) { _ = try ShapeAlphaRequest.readSettings(at: settings) }
            passed.append(label)
        }
        try Data(#"{"steps":15,"resolution":48,"seed":42}"#.utf8).write(to: settings)
        try reject("grid48RequiresExplicitProfile") { _ = try ShapeAlphaRequest.readSettings(at: settings) }
        _ = try ShapeAlphaRequest.readSettings(at: settings, profile: .grid48Experiment)
        passed.append("grid48RequiresExplicitProfile")

        let rgba = directory.appendingPathComponent("rgba.png")
        let rgb = directory.appendingPathComponent("rgb.png")
        try writeImage(rgba, withAlpha: true)
        try writeImage(rgb, withAlpha: false)
        try ShapeAlphaRequest.validateForeground(at: rgba)
        try reject("rgb") { try ShapeAlphaRequest.validateForeground(at: rgb) }
        try reject("unreadable") { try ShapeAlphaRequest.validateForeground(at: settings) }
        passed += ["rgba", "rgb", "unreadable"]

        let points: [SIMD3<Float>] = [.zero, SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)]
        let faces: [UInt32] = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
        try ShapeMeshValidation.validate(points: points, indices: faces)
        let badMeshes: [(String, [SIMD3<Float>], [UInt32])] = [
            ("empty", [], []), ("nan", [SIMD3(.nan, 0, 0)] + points.dropFirst(), faces),
            ("open", points, Array(faces.dropLast(3))),
            ("winding", points, [0, 1, 2] + faces.dropFirst(3)),
            ("negativeVolume", points, [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2]),
        ]
        for (label, vertices, indices) in badMeshes {
            try reject(label) { try ShapeMeshValidation.validate(points: vertices, indices: indices) }
            passed.append(label)
        }
        passed.append("tetrahedron")

        let saved = try ShapeAlphaOutput.create(under: directory, runID: UUID())
        let payload = Data("fixture geometry".utf8)
        let glb = try saved.publish(write: { try payload.write(to: $0) }, beforeCommit: {})
        let hash = try SHA256.hash(data: Data(contentsOf: glb))
        try reject("duplicateRunID") { _ = try ShapeAlphaOutput.create(under: directory, runID: saved.runID) }
        let failed = try ShapeAlphaOutput.create(under: directory, runID: UUID())
        try reject("writeFailure") {
            _ = try failed.publish(write: {
                try payload.write(to: $0)
                throw CocoaError(.fileWriteUnknown)
            }, beforeCommit: {})
        }
        let cancelled = try ShapeAlphaOutput.create(under: directory, runID: UUID())
        try reject("cancelledBeforePublish") {
            _ = try cancelled.publish(write: { try payload.write(to: $0) }, beforeCommit: {
                throw CancellationError()
            })
        }
        guard try SHA256.hash(data: Data(contentsOf: glb)) == hash,
              try files.contentsOfDirectory(atPath: failed.directory.path).isEmpty,
              try files.contentsOfDirectory(atPath: cancelled.directory.path).isEmpty else {
            throw generationFixtureError("partial output or modified prior GLB")
        }
        let interrupted = try ShapeAlphaOutput.create(under: directory, runID: UUID())
        let newGLB = try interrupted.publish(write: { try payload.write(to: $0) }, beforeCommit: {})
        let telemetry = interrupted.directory.appendingPathComponent("telemetry.jsonl")
        let receipt = interrupted.directory.appendingPathComponent("receipt.json")
        let initialEvents = "validation\nexport\n"
        try Data(initialEvents.utf8).write(to: telemetry)
        try files.createDirectory(at: receipt, withIntermediateDirectories: false)
        let log = try FileHandle(forWritingTo: telemetry)
        defer { try? log.close() }
        _ = try log.seekToEnd()
        let success = try ShapeRunPublication.finish(log: log, output: newGLB) {
            try log.write(contentsOf: Data("success\nreleased\n".utf8))
            try Data("success".utf8).write(to: receipt, options: .atomic)
        } recordFailure: { _ in
            try files.removeItem(at: receipt)
            try log.write(contentsOf: Data("failed\nreleased\n".utf8))
            try Data("failed".utf8).write(to: receipt, options: .atomic)
        }
        guard !success, !files.fileExists(atPath: newGLB.path),
              try String(contentsOf: telemetry, encoding: .utf8) == initialEvents + "failed\nreleased\n",
              try String(contentsOf: receipt, encoding: .utf8) == "failed",
              try SHA256.hash(data: Data(contentsOf: glb)) == hash else {
            throw generationFixtureError("receipt failure did not roll back the new result")
        }
        passed.append("receiptWriteFailure")
        let stopCases: [(String, Double, String, ShapeAlphaStop.Reason?, ShapeAlphaStop.Reason?)] = [
            ("reserveBoundary", 384.0, "nominal", nil, nil),
            ("lowMemory", 383.0, "nominal", nil, ShapeAlphaStop.Reason.lowMemory),
            ("criticalThermal", 1024.0, "critical", nil, .criticalThermal),
            ("userCancel", 1024.0, "nominal", .userCancelled, .userCancelled),
            ("leftForeground", 1024.0, "nominal", .leftForeground, .leftForeground),
        ]
        for (label, available, thermal, request, expected) in stopCases {
            let stop = ShapeAlphaStop()
            if let request {
                stop.request(request)
                stop.request(.memoryWarning)
            }
            do {
                try stop.check(availableMiB: available, thermalState: thermal)
                guard expected == nil else { throw generationFixtureError("did not stop for \(label)") }
            } catch let reason as ShapeAlphaStop.Reason where reason == expected {
                // The first stop reason wins across cancellation and platform events.
            }
            passed.append(label)
        }
        for injectedFirst in [true, false] {
            let stop = ShapeAlphaStop()
            stop.request(.memoryWarning, injected: injectedFirst)
            stop.request(.memoryWarning, injected: !injectedFirst)
            guard stop.firstRequestWasInjected == injectedFirst, stop.didReceiveMemoryWarning else {
                throw generationFixtureError("later notification changed the first warning source")
            }
        }
        passed.append("firstWarningSource")
        return passed + ["duplicateRunID", "writeFailure", "cancelledBeforePublish", "priorOutputPreserved"]
    }

    private static func writeImage(_ url: URL, withAlpha: Bool) throws {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let alpha: CGImageAlphaInfo = withAlpha ? .premultipliedLast : .noneSkipLast
        guard let context = CGContext(data: nil, width: 4, height: 4, bitsPerComponent: 8,
                                      bytesPerRow: 16, space: colorSpace, bitmapInfo: alpha.rawValue),
              let encoder = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw generationFixtureError("image fixture setup failed")
        }
        context.setFillColor(CGColor(red: 0.5, green: 0.1, blue: 0.1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 3, height: 3))
        guard let image = context.makeImage() else { throw generationFixtureError("image fixture allocation failed") }
        CGImageDestinationAddImage(encoder, image, nil)
        guard CGImageDestinationFinalize(encoder) else { throw generationFixtureError("image fixture write failed") }
    }

    private static func reject(_ label: String, _ operation: () throws -> Void) throws {
        do {
            try operation()
        } catch {
            return
        }
        throw generationFixtureError("accepted invalid generation fixture \(label)")
    }

    private static func generationFixtureError(_ message: String) -> NSError {
        NSError(domain: "ShapeAlphaFixture", code: 2, userInfo: [NSLocalizedDescriptionKey: message])
    }
}
