import MLX

/// Shared Quality trajectory for generated conditions and frozen fixture replay.
package enum PaintDenoising {
    package static let steps = 15
    package static let azimuths = PaintGeometry.cameras.map { Float($0.azimuth) }

    /// A single denoising step for callers that need progress or bounded
    /// diagnostics without retaining the complete diffusion trajectory.
    package struct TrajectoryStep {
        package let index: Int
        package let timestep: Int
        package let noise: MLXArray
        package let guided: MLXArray
        package let latent: MLXArray
    }

    package static func scheduleArrays(_ schedule: PaintScheduler) -> [String: MLXArray] {
        ["timestep": MLXArray(schedule.timesteps.map(Int32.init)), "sigma": MLXArray(schedule.sigmas)]
    }

    package static func run(
        initial: MLXArray, condition: PaintDenoisingCondition, schedule: inout PaintScheduler,
        network: PaintInnerUNet, sequentialCFG: Bool, bounded: Bool, reuseStages: Bool = false,
        frozen: [String: MLXArray]? = nil, progress: (String) throws -> Void,
        trajectory: (([String: MLXArray]) throws -> Void)? = nil,
        trajectoryStep: ((TrajectoryStep) throws -> Void)? = nil,
        diagnostic: ((Int, Int, String, MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        guard trajectory == nil || trajectoryStep == nil else {
            throw RuntimeError.invalidInput("Choose complete or streaming Paint trajectory capture")
        }
        var records = trajectory == nil ? nil : scheduleArrays(schedule)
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
                                            bounded: bounded, reuseStages: reuseStages,
                                            blockCompleted: { branch, key in
                    try progress("step_\(index)_branch_\(branch)_\(key)_end")
                }, branchCompleted: { branch in
                    try progress("step_\(index)_branch_\(branch)_end")
                }, diagnostic: diagnostic.map { callback in { branch, key, value in
                    callback(index, branch, key, value)
                } })
                : network.predict(sample: input, timestep: timestep, conditions: condition,
                                  bounded: bounded) { key in
                    try progress("step_\(index)_\(key)_end")
                }
            let guided = try guidance.combine(noise)
            latents = try schedule.step(prediction: guided, timestep: timestep, sample: latents)
            eval(noise, guided, latents)
            if let trajectoryStep {
                try trajectoryStep(TrajectoryStep(index: index, timestep: timestep,
                                                   noise: noise, guided: guided, latent: latents))
            } else {
                records?["noise_\(index)"] = noise
                records?["guided_\(index)"] = guided
                records?["latent_\(index)"] = latents
            }
            try progress("step_\(index)_end")
        }
        if let records, let trajectory {
            eval(records)
            try trajectory(records)
        }
        return latents
    }
}
