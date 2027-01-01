import Foundation
import Hunyuan3DKit
import MLX

/// Replays the first Paint ResNet convolution from frozen FP16 operands.
public enum PaintConv1Fixture {
    public static func run(input: URL, output: URL) throws {
        let destination = try PaintFixtureOutput(output)
        let values = try loadArrays(url: input)
        guard values.count == 3, let activation = values["input"],
              let weight = values["weight"], let bias = values["bias"],
              activation.shape == [12, 64, 64, 320],
              weight.shape == [320, 3, 3, 320], bias.shape == [320],
              activation.dtype == .float16, weight.dtype == .float16, bias.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected FP16 conv1 activation (NHWC), weights (OHWI) and bias")
        }
        guard Device.defaultDevice() == .gpu else {
            throw RuntimeError.invalidInput("Frozen Paint conv1 replay requires MLX GPU")
        }
        let preBias = conv2d(activation, weight, stride: 1, padding: 1)
        let biased = preBias + bias
        eval(preBias, biased)
        try destination.publish(["pre_bias": preBias, "conv1": biased])
    }
}
