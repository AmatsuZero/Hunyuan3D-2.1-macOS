import Foundation
import MLX
import MLXNN

/// Hunyuan3D 2.1 Shape DiT with sequential guidance and an evaluation boundary per block.
public struct ShapeDiT {
    private static let depth = 21
    private let projections: ModelWeights
    private let blockWeights: (Int) throws -> ModelWeights
    private let expertRows: ShapeExpertRows

    public init(safetensors source: URL, affineBits: Int, streamBlocks: Bool = true) throws {
        try self.init(safetensors: source, affineBits: affineBits, streamBlocks: streamBlocks, expertRows: .fixed)
    }

    package init(safetensors source: URL, affineBits: Int, streamBlocks: Bool = true,
                 expertRows: ShapeExpertRows) throws {
        self.expertRows = expertRows
        let weights = try ModelWeights(safetensors: source, affineBits: affineBits)
        projections = weights.retaining(prefixes: ["x_embedder.", "t_embedder.", "final_layer."])
        // The SafeTensors loader supplies lazy per-tensor reads. Reloading gives each
        // evaluated block its own lifetime without materializing the whole checkpoint.
        if streamBlocks {
            blockWeights = { index in
                try ModelWeights(safetensors: source, affineBits: affineBits).scoped(to: "blocks.\(index)")
            }
        } else {
            blockWeights = { weights.scoped(to: "blocks.\($0)") }
        }
    }

    public func predict(_ latent: MLXArray, timestep: Float, condition: MLXArray,
                        didEvaluateBlock: ((Int) throws -> Void)? = nil) throws -> MLXArray {
        guard latent.ndim == 3, latent.dim(0) == 1, latent.dim(-1) == 64, latent.dtype == .float16,
              condition.ndim == 3, condition.dim(0) == 1, condition.dim(-1) == 1024,
              condition.dtype == latent.dtype, timestep.isFinite else {
            throw RuntimeError.invalidInput("Expected FP16 Shape latent [1,N,64] and condition [1,M,1024]")
        }
        let frequency = MLXArray(Float16(timestep)).asType(.float32)
            * exp(-Float(log(10000.0)) * arange(1024, dtype: .float32) / 1024)
        let timeInput = concatenated([sin(frequency), cos(frequency)]).asType(latent.dtype)
        let time = try projections.linear("t_embedder.mlp_2",
            gelu(projections.linear("t_embedder.mlp_0", timeInput.reshaped(1, 1, -1))))
        var hidden = concatenated([time, try projections.linear("x_embedder", latent)], axis: 1)
        var skips: [MLXArray] = []
        let midpoint = Self.depth / 2

        for index in 0..<Self.depth {
            let block = ShapeMoEBlock(weights: try blockWeights(index), heads: 16, useMoE: index >= 15)
            hidden = try block.forward(hidden, condition: condition,
                                       skip: index > midpoint ? skips.removeLast() : nil, expertRows: expertRows)
            eval(hidden)
            if index < midpoint {
                skips.append(hidden)
            }
            try didEvaluateBlock?(index)
        }
        let normalized = try projections.norm("final_layer.norm_final", hidden, eps: 1e-6)
        let result = try projections.linear("final_layer.linear", normalized[0..., 1...])
        eval(result)
        return result
    }

    public func denoise(_ noise: MLXArray, condition: MLXArray, steps: Int, guidance: Float = 5,
                        didEvaluateBlock: ((Int, Int, Int) throws -> Void)? = nil) throws -> MLXArray {
        try denoise(noise, condition: condition, steps: steps, guidance: guidance,
                    captureFirstPrediction: nil, didEvaluateBlock: didEvaluateBlock)
    }

    package static func schedule(steps: Int) throws -> (sigmas: [Float], timesteps: [Float]) {
        guard steps >= 2 else { throw RuntimeError.invalidInput("Shape denoising requires at least two steps") }
        let sigmas = (0..<steps).map { Float(Double($0) / Double(steps - 1)) }
        return (sigmas + [1], sigmas.map { ($0 * 1000) / 1000 })
    }

    package func denoise(_ noise: MLXArray, condition: MLXArray, steps: Int, guidance: Float = 5,
                         captureFirstPrediction: ((MLXArray) -> Void)?,
                         didEvaluateBlock: ((Int, Int, Int) throws -> Void)? = nil) throws -> MLXArray {
        guard guidance.isFinite else {
            throw RuntimeError.invalidInput("Shape denoising requires at least two steps and finite guidance")
        }
        let schedule = try Self.schedule(steps: steps)
        let unconditional = zeros(condition.shape, dtype: condition.dtype)
        var latent = noise
        for index in 0..<steps {
            let sigma = schedule.sigmas[index]
            let next = schedule.sigmas[index + 1]
            let timestep = schedule.timesteps[index]
            var prediction = try predict(latent, timestep: timestep, condition: condition) {
                try didEvaluateBlock?(index, 0, $0)
            }
            if index == 0 { captureFirstPrediction?(prediction) }
            if guidance >= 0 {
                let unconditioned = try predict(latent, timestep: timestep, condition: unconditional) {
                    try didEvaluateBlock?(index, 1, $0)
                }
                prediction = unconditioned + guidance * (prediction - unconditioned)
            }
            let delta = MLXArray(Float16(next - sigma)) * prediction
            latent = (latent.asType(.float32) + delta.asType(.float32)).asType(prediction.dtype)
            eval(latent)
        }
        return latent
    }
}
