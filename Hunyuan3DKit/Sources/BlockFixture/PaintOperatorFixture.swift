import Foundation
import Hunyuan3DKit
import MLX

/// Replays isolated frozen dense operators without running the Paint UNet.
public enum PaintOperatorFixture {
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
