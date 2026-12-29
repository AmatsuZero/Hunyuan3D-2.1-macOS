import Foundation
import Hunyuan3DKit
import MLX

public enum ShapeFixture {
    private static let alphaExpertRows: ShapeExpertRows = .compact
    public static var alphaExpertRowsPolicy: String { alphaExpertRows.rawValue }

    private struct GenerationConfiguration: Decodable {
        let steps: Int
        let resolution: Int
        let seed: UInt64
    }

    public static func runBlock(directory: URL, output: URL) throws {
        try requireFresh(output)
        let input = try ModelWeights(safetensors: directory.appendingPathComponent("input.safetensors"))
        let weights = try ModelWeights(safetensors: directory.appendingPathComponent("shape-q8-block.safetensors"),
                                       affineBits: 8)
        let block = ShapeMoEBlock(weights: weights, heads: 16)
        let result = try block.forward(input.tensor("shape_input"), condition: input.tensor("shape_condition"),
                                       skip: input.tensor("shape_skip"), expertRows: alphaExpertRows)
        eval(result)
        try save(arrays: ["prediction": result], url: output)
    }

    public static func runPrediction(directory: URL, output: URL,
                                     didEvaluateBlock: ((Int) throws -> Void)? = nil) throws {
        try requireFresh(output)
        let input = try ModelWeights(safetensors: directory.appendingPathComponent("input.safetensors"))
        let dit = try ShapeDiT(safetensors: directory.appendingPathComponent("shape-dit-q8-blocks-only.safetensors"),
                               affineBits: 8, expertRows: alphaExpertRows)
        let result = try dit.predict(input.tensor("latent"), timestep: 0, condition: input.tensor("condition"),
                                     didEvaluateBlock: didEvaluateBlock)
        try save(arrays: ["prediction": result], url: output)
    }

    public static func runCondition(directory: URL, output: URL) throws {
        try requireFresh(output)
        let input = directory.appendingPathComponent("foreground.png")
        let weights = directory.appendingPathComponent("shape-conditioner-dinov2l-float16.safetensors")
        let pixels = try ShapeCondition.pixelValues(foreground: input)
        let condition = try ShapeCondition(safetensors: weights).encode(pixelValues: pixels)
        try save(arrays: ["pixels": pixels, "condition": condition], url: output)
    }

    public static func runDecode(directory: URL, output: URL, progress: ((String) throws -> Void)? = nil) throws {
        try requireFresh(output)
        let input = try ModelWeights(safetensors: directory.appendingPathComponent("input.safetensors"))
        let resolution = try configuration(directory).resolution
        let shape = try ShapeOnly.decode(latent: input.tensor("latent"),
                                        weights: directory.appendingPathComponent("shape-vae-decoder-float16.safetensors"),
                                        resolution: resolution, progress: progress)
        try shape.writeGLB(to: output)
    }

    public static func runVAEParity(directory: URL, output: URL) throws {
        try requireFresh(output)
        let input = try ModelWeights(safetensors: directory.appendingPathComponent("input.safetensors"))
        let vae = try ShapeVAE(safetensors: directory.appendingPathComponent("shape-vae-decoder-float16.safetensors"))
        let decoded = try vae.decode(input.tensor("latent"))
        let axis: [Float] = [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1]
        var coordinates: [Float] = []
        for x in axis {
            for y in axis {
                for z in axis {
                    coordinates.append(contentsOf: [x, y, z])
                }
            }
        }
        let points = MLXArray(coordinates, [1, coordinates.count / 3, 3]).asType(.float16)
        let logits = try vae.volumeDecoder(decoded).query(points)
        try save(arrays: ["decoded": decoded, "points": points, "logits": logits], url: output)
    }

    public static func runGeneration(directory: URL, output: URL,
                                     progress: ((String) throws -> Void)? = nil) throws {
        try requireFresh(output)
        let settings = try configuration(directory)
        let shape = try ShapeOnly.generate(
            foreground: directory.appendingPathComponent("foreground.png"),
            conditioner: directory.appendingPathComponent("shape-conditioner-dinov2l-float16.safetensors"),
            dit: directory.appendingPathComponent("shape-dit-q8-blocks-only.safetensors"),
            vae: directory.appendingPathComponent("shape-vae-decoder-float16.safetensors"),
            steps: settings.steps, resolution: settings.resolution, seed: settings.seed, progress: progress)
        try shape.writeGLB(to: output)
    }

    public static func runAlpha(directory: URL, outputRoot: URL, runID: UUID,
                                profile: ShapeAlphaProfile = .baseline,
                                didReserve: ((URL) throws -> Void)? = nil,
                                didValidate: ((String) throws -> Void)? = nil,
                                progress: @escaping (String) throws -> Void) throws -> URL {
        let output = try ShapeAlphaOutput.create(under: outputRoot, runID: runID)
        try didReserve?(output.directory)
        try progress("validation")
        let settings = try ShapeAlphaRequest.readSettings(
            at: directory.appendingPathComponent("settings.json"), profile: profile)
        let foreground = try ShapeAlphaRequest.validateForeground(at: directory.appendingPathComponent("foreground.png"))
        let bundle = try ShapeBundle.validate(at: directory.appendingPathComponent("bundle", isDirectory: true))
        try didValidate?(bundle.manifestSHA256)
        let shape = try ShapeOnly.generate(
            foreground: foreground, conditioner: bundle.conditioner, dit: bundle.dit, vae: bundle.vae,
            steps: settings.steps, resolution: settings.resolution, seed: settings.seed, expertRows: alphaExpertRows
        ) { event in
            switch event {
            case "conditioning_start": try progress("conditioning")
            case "conditioning_done": try progress("denoising")
            case "vae_start": try progress("decoding")
            default: break
            }
            try progress(event)
        }
        try progress("export")
        try ShapeMeshValidation.validate(points: shape.points, indices: shape.indices)
        return try output.publish(write: { try shape.writeGLB(to: $0) },
                                  beforeCommit: { try progress("publish") })
    }

    public static func runAlphaParity(directory: URL, output: URL, profile: ShapeAlphaProfile = .baseline,
                                      progress: @escaping (String) throws -> Void) throws {
        try requireFresh(output)
        let bundle = try ShapeBundle.validate(at: directory.appendingPathComponent("bundle", isDirectory: true))
        let input = try ModelWeights(safetensors: directory.appendingPathComponent("input.safetensors"))
        let latent = try input.tensor("latent")
        guard latent.shape == [1, 4096, 64], latent.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected FP16 [1,4096,64] fixture latent")
        }
        let image = try ShapeAlphaRequest.validateForeground(at: directory.appendingPathComponent("foreground.png"))
        try progress("conditioning")
        let pixels = try ShapeCondition.pixelValues(foreground: image)
        let condition = try ShapeCondition(safetensors: bundle.conditioner).encode(pixelValues: pixels)
        Memory.clearCache()
        try progress("denoising")
        let settings = try ShapeAlphaRequest.readSettings(
            at: directory.appendingPathComponent("settings.json"), profile: profile)
        let schedule = try ShapeDiT.schedule(steps: settings.steps)
        var firstPrediction: MLXArray?
        let denoised = try ShapeDiT(safetensors: bundle.dit, affineBits: 8, expertRows: alphaExpertRows)
            .denoise(latent, condition: condition, steps: settings.steps,
                     captureFirstPrediction: { firstPrediction = $0 }) { step, pass, block in
                try progress("dit_\(step)_\(pass)_\(block)")
            }
        guard let firstPrediction else { throw RuntimeError.invalidInput("Missing first prediction fixture") }
        Memory.clearCache()
        try progress("decoding")
        let vae = try ShapeVAE(safetensors: bundle.vae)
        let decoder = try vae.volumeDecoder(vae.decode(denoised))
        let logits = try ShapeSurface.sample(decoder: decoder, resolution: settings.resolution) {
            try progress("volume_\($0)_\($1)")
        }
        let points = ShapeSurface.coordinates(resolution: settings.resolution)
        try save(arrays: [
            "pixels": pixels, "condition": condition, "first_prediction": firstPrediction, "denoised": denoised,
            "points": MLXArray(points, [1, logits.count, 3]), "logits": MLXArray(logits, [1, logits.count, 1]),
            "sigmas": MLXArray(schedule.sigmas), "timesteps": MLXArray(schedule.timesteps),
        ], url: output)
    }

    public static func runSurfaceParity(input: URL, output: URL) throws {
        try requireFresh(output)
        let tensor = try ModelWeights(safetensors: input).tensor("logits")
        guard tensor.shape == [1, 35_937, 1] else {
            throw RuntimeError.invalidInput("Expected [1,35937,1] alpha occupancy fixture")
        }
        let surface = try ShapeSurface(logits: tensor.asArray(Float.self), resolution: 32)
        try ShapeMeshValidation.validate(points: surface.points, indices: surface.indices)
        try surface.writeGLB(to: output)
    }

    private static func configuration(_ directory: URL) throws -> GenerationConfiguration {
        let source = directory.appendingPathComponent("settings.json")
        return try JSONDecoder().decode(GenerationConfiguration.self, from: Data(contentsOf: source))
    }

    private static func requireFresh(_ output: URL) throws {
        guard !FileManager.default.fileExists(atPath: output.path) else {
            throw CocoaError(.fileWriteFileExists)
        }
    }
}
