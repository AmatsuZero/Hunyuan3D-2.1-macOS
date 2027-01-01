import Foundation
import Hunyuan3DKit
import MLX

/// Replays isolated frozen dense operators without running the Paint UNet.
public enum PaintOperatorFixture {
    /// Replays the first spatial-transformer projection from frozen FP16 operands.
    public static func runSpatialProjIn(input: URL, output: URL) throws {
        let destination = try PaintFixtureOutput(output)
        guard Device.defaultDevice() == .gpu else {
            throw RuntimeError.invalidInput("Frozen Paint spatial projection replay requires MLX GPU")
        }
        let inputs = try loadArrays(url: input)
        guard inputs.count == 3, let normalized = inputs["norm"],
              let weight = inputs["weight"], let bias = inputs["bias"],
              normalized.shape == [12, 4096, 320], weight.shape == [320, 320], bias.shape == [320],
              normalized.dtype == .float16, weight.dtype == .float16, bias.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected FP16 first spatial projection norm, weights and bias")
        }
        // Dense Inner UNet uses fused bias. Keep the full branch shape so the
        // control has the same matrix dimensions as the in-graph projection.
        let fused = addMM(bias, normalized, weight.T)
        let product = matmul(normalized, weight.T)
        let splitBias = product + bias
        let float32 = addMM(bias.asType(.float32), normalized.asType(.float32),
                            weight.asType(.float32).T).asType(.float16)
        eval(fused, product, splitBias, float32)
        try destination.publish(["fused_fp16": fused, "product_fp16": product,
                                 "split_bias_fp16": splitBias, "fused_fp32_cast_fp16": float32])
    }

    /// Replays both output projections of the first self-attention layer.
    public static func runSelfAttentionOutput(input: URL, output: URL) throws {
        let destination = try PaintFixtureOutput(output)
        guard Device.defaultDevice() == .gpu else {
            throw RuntimeError.invalidInput("Frozen Paint self-attention output replay requires MLX GPU")
        }
        let inputs = try loadArrays(url: input)
        let lanes = ["albedo", "material"]
        guard inputs.count == lanes.count * 3 else {
            throw RuntimeError.invalidInput("Expected two frozen Paint self-attention projections")
        }
        let operands = try lanes.map { lane -> (MLXArray, MLXArray, MLXArray) in
            guard let attention = inputs["\(lane).attention"], let weight = inputs["\(lane).weight"],
                  let bias = inputs["\(lane).bias"], attention.shape == [6, 4096, 320],
                  weight.shape == [320, 320], bias.shape == [320],
                  attention.dtype == .float16, weight.dtype == .float16, bias.dtype == .float16 else {
                throw RuntimeError.invalidInput("Invalid FP16 Paint self-attention projection operands for \(lane)")
            }
            return (attention, weight, bias)
        }
        var values: [String: MLXArray] = [:]
        for (lane, (attention, weight, bias)) in zip(lanes, operands) {
            let fused = addMM(bias, attention, weight.T)
            let product = matmul(attention, weight.T)
            let split = product + bias
            let wide = addMM(bias.asType(.float32), attention.asType(.float32),
                             weight.asType(.float32).T).asType(.float16)
            eval(fused, split, wide)
            values["\(lane).fused_fp16"] = fused
            values["\(lane).split_bias_fp16"] = split
            values["\(lane).fused_fp32_cast_fp16"] = wide
        }
        try destination.publish(values)
    }

    public static func run(time: URL, conv: URL, weights: URL, output: URL) throws {
        let destination = try PaintFixtureOutput(output)
        guard Device.defaultDevice() == .gpu else {
            throw RuntimeError.invalidInput("Frozen Paint operator replay requires MLX GPU")
        }
        let timeValues = try loadArrays(url: time)
        let convValues = try loadArrays(url: conv)
        let weightValues = try loadArrays(url: weights)
        var values: [String: MLXArray] = [:]

        for scope in ["sequential", "batch"] {
            for (layer, width) in [("linear_1", 320), ("linear_2", 1280)] {
                let name = "time_embedding.\(layer)"
                guard let input = timeValues["\(scope).\(name).input"],
                      let weight = weightValues["\(name).weight"],
                      let bias = weightValues["\(name).bias"],
                      input.shape == [12, width], weight.shape == [1280, width],
                      bias.shape == [1280], input.dtype == .float16,
                      weight.dtype == .float16, bias.dtype == .float16 else {
                    throw RuntimeError.invalidInput("Invalid frozen timestep operands for \(scope).\(name)")
                }
                // The batch trace retains its first 12 rows. The timestep
                // embedding repeats those rows across the three CFG branches.
                let rows = scope == "batch" ? concatenated([input, input, input], axis: 0) : input
                values["\(scope).\(name)"] = addMM(bias, rows, weight.T)
            }
        }

        guard let kernel = weightValues["down_block_1.resnets.0.conv2.weight"],
              let bias = weightValues["down_block_1.resnets.0.conv2.bias"],
              kernel.shape == [640, 3, 3, 640], bias.shape == [640],
              kernel.dtype == .float16, bias.dtype == .float16 else {
            throw RuntimeError.invalidInput("Invalid frozen conv2 weights")
        }
        let lanes = ["batch", "control.0", "control.1", "control.2",
                     "inject.0", "inject.1", "inject.2"]
        for lane in lanes {
            let rows = lane == "batch" ? 36 : 12
            guard let input = convValues["\(lane).input"],
                  input.shape == [rows, 32, 32, 640], input.dtype == .float16 else {
                throw RuntimeError.invalidInput("Invalid frozen conv2 input for \(lane)")
            }
            let result = conv2d(input, kernel, stride: 1, padding: 1) + bias
            eval(result)
            values["conv2.\(lane)"] = result
        }

        eval(Array(values.values))
        try destination.publish(values)
    }
}
