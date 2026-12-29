import MLX

/// Shared Quality trajectory for generated conditions and frozen fixture replay.
package enum PaintDenoising {
    package static let steps = 15
    package static let azimuths = PaintGeometry.cameras.map { Float($0.azimuth) }

    package static func run(
        initial: MLXArray, condition: PaintDenoisingCondition, schedule: inout PaintScheduler,
        network: PaintInnerUNet, sequentialCFG: Bool, bounded: Bool,
        frozen: [String: MLXArray]? = nil, progress: (String) throws -> Void,
        record: (Int, MLXArray, MLXArray, MLXArray) -> Void = { _, _, _, _ in }
    ) throws -> MLXArray {
        let times = schedule.timesteps
        let geometry = initial[0..., 4...]
        var latents = initial[0 ..< 12, 0 ..< 4]
        let guidance = try PaintGuidance(guidance: 3, azimuths: azimuths)
        for (index, timestep) in times.enumerated() {
            try progress("step_\(index)_start")
            if index > 0, let frozen {
                guard let previous = frozen["latent_\(index - 1)"], previous.shape == latents.shape,
                      previous.dtype == latents.dtype else {
                    throw RuntimeError.invalidInput("Missing frozen Paint latent for step \(index)")
                }
                latents = previous
            }
            let input = index == 0 ? initial
                : concatenated([concatenated([latents, latents, latents], axis: 0), geometry], axis: 1)
            let noise = try sequentialCFG
                ? network.predictSequential(sample: input, timestep: timestep, conditions: condition,
                                            bounded: bounded,
                                            blockCompleted: { branch, key in
                    try progress("step_\(index)_branch_\(branch)_\(key)_end")
                }, branchCompleted: { branch in
                    try progress("step_\(index)_branch_\(branch)_end")
                })
                : network.predict(sample: input, timestep: timestep, conditions: condition,
                                  bounded: bounded) { key in
                    try progress("step_\(index)_\(key)_end")
                }
            let guided = try guidance.combine(noise)
            latents = try schedule.step(prediction: guided, timestep: timestep, sample: latents)
            eval(noise, guided, latents)
            record(index, noise, guided, latents)
            try progress("step_\(index)_end")
        }
        return latents
    }
}
