import Foundation
import Hunyuan3DKit
import MLX

public enum BlockFixture {
    public static func run(input source: URL, output: URL) throws {
        let directory = source.deletingLastPathComponent()
        let input = try ModelWeights(safetensors: source)
        let shape = ShapeMoEBlock(weights: try ModelWeights(safetensors: directory
            .appendingPathComponent("shape-weights.safetensors")), heads: 16)
        let shapeOutput = try shape(input.tensor("shape_input"), condition: input.tensor("shape_condition"),
                                    skip: input.tensor("shape_skip"))
        eval(shapeOutput)
        let paint = PaintTransformerBlock(weights: try ModelWeights(safetensors: directory
            .appendingPathComponent("paint-weights.safetensors")), heads: 5)
        let paintOutput = try paint(input.tensor("paint_input"), text: input.tensor("paint_text"),
                                    reference: input.tensor("paint_reference"), dino: input.tensor("paint_dino"),
                                    views: 2, referenceScale: 0.8, multiviewScale: 0.7,
                                    rotary: (input.tensor("paint_cos"), input.tensor("paint_sin")))
        eval(paintOutput)
        try save(arrays: ["shape": shapeOutput, "paint": paintOutput], url: output)
    }
}
