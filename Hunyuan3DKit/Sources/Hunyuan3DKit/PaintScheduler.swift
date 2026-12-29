import Foundation
import MLX

/// Paint's second-order UniPC schedule with trailing timesteps and v-prediction.
package struct PaintScheduler {
    private struct Config: Decodable {
        let betaStart: Double
        let betaEnd: Double
        let numTrainTimesteps: Int
        let betaSchedule: String
        let timestepSpacing: String
        let predictionType: String
        let rescaleBetasZeroSnr: Bool
        let solverOrder: Int?
        let solverType: String?
        let predictX0: Bool?
        let lowerOrderFinal: Bool?
        let thresholding: Bool?
        let useKarrasSigmas: Bool?
        let finalSigmasType: String?
        let disableCorrector: [Int]?
        let trainedBetas: [Float]?

        var supported: Bool {
            betaSchedule == "scaled_linear" && timestepSpacing == "trailing"
                && predictionType == "v_prediction" && rescaleBetasZeroSnr
                && (solverOrder ?? 2) == 2 && (solverType ?? "bh2") == "bh2"
                && (predictX0 ?? true) && (lowerOrderFinal ?? true)
                && !(thresholding ?? false) && !(useKarrasSigmas ?? false)
                && (finalSigmasType ?? "zero") == "zero" && (disableCorrector ?? []).isEmpty
                && trainedBetas == nil
        }
    }

    package let timesteps: [Int]
    package let sigmas: [Float]
    private var stepIndex = 0
    private var previousOrder = 0
    private var lastSample: MLXArray?
    private var latestOutput: MLXArray?
    private var olderOutput: MLXArray?

    package init(config: URL, steps: Int) throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let data = try Data(contentsOf: config)
        let settings = try decoder.decode(Config.self, from: data)
        let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let trainingCount = settings.numTrainTimesteps
        guard settings.supported, object?["solver_p"] == nil || object?["solver_p"] is NSNull,
              trainingCount >= 2, steps > 0, steps <= trainingCount,
              settings.betaStart > 0, settings.betaEnd > settings.betaStart, settings.betaEnd < 1 else {
            throw RuntimeError.invalidInput("Unsupported Paint UniPC schedule")
        }

        let start = settings.betaStart.squareRoot(), end = settings.betaEnd.squareRoot()
        let increment = (end - start) / Double(trainingCount - 1)
        var product: Float = 1
        var rootAlphas = (0 ..< trainingCount).map { index in
            let rootBeta = Float(index == trainingCount - 1 ? end : start + Double(index) * increment)
            product *= 1 - rootBeta * rootBeta
            return product.squareRoot()
        }
        let first = rootAlphas[0], last = rootAlphas[trainingCount - 1]
        let rescale = first / (first - last)
        for i in rootAlphas.indices {
            rootAlphas[i] = (rootAlphas[i] - last) * rescale
        }
        let alphaBars = rootAlphas.map { $0 * $0 }
        guard alphaBars[trainingCount - 2] > 0 else {
            throw RuntimeError.invalidInput("Degenerate Paint UniPC schedule")
        }
        product = alphaBars[0]
        var accumulated = [product]
        for index in 1 ..< trainingCount {
            product *= alphaBars[index] / alphaBars[index - 1]
            accumulated.append(product)
        }
        accumulated[trainingCount - 1] = 1.0 / 16_777_216.0
        guard accumulated.allSatisfy({ $0 > 0 && $0 <= 1 }) else {
            throw RuntimeError.invalidInput("Nonfinite Paint UniPC training schedule")
        }
        let stride = Double(trainingCount) / Double(steps)
        let actualStride = Double(trainingCount) - (Double(trainingCount) - stride)
        let times = (0 ..< steps).map { index in
            Int((Double(trainingCount) - Double(index) * actualStride).rounded(.toNearestOrEven)) - 1
        }
        timesteps = times
        sigmas = times.map { index in
            let alpha = accumulated[index]
            return ((1 - alpha) / alpha).squareRoot()
        } + [0]
    }

    package mutating func step(prediction: MLXArray, timestep: Int, sample: MLXArray) throws -> MLXArray {
        guard stepIndex < timesteps.count, timestep == timesteps[stepIndex],
              prediction.shape == sample.shape, prediction.dtype == sample.dtype else {
            throw RuntimeError.invalidInput("Paint UniPC timestep or tensor mismatch")
        }
        let (alpha, sigma) = coefficients(stepIndex)
        let converted = sample * alpha - prediction * sigma
        var corrected = sample
        if let latestOutput, let lastSample {
            corrected = correct(current: converted, lastSample: lastSample, latest: latestOutput)
        }
        let order = min(2, timesteps.count - stepIndex, stepIndex + 1)
        let next = predict(corrected, current: converted, prior: latestOutput, order: order)
        lastSample = corrected
        olderOutput = latestOutput
        latestOutput = converted
        previousOrder = order
        stepIndex += 1
        return next.asType(sample.dtype)
    }

    private func coefficients(_ index: Int) -> (alpha: Float, sigma: Float) {
        let sigma = sigmas[index]
        let alpha: Float = 1 / (sigma * sigma + 1).squareRoot()
        return (alpha, sigma * alpha)
    }

    private func lambda(_ index: Int) -> Float {
        let (alpha, sigma) = coefficients(index)
        return sigma == 0 ? .infinity : log(alpha) - log(sigma)
    }

    private func predict(_ sample: MLXArray, current: MLXArray, prior: MLXArray?, order: Int) -> MLXArray {
        let (alpha, sigma) = coefficients(stepIndex + 1)
        let h = lambda(stepIndex + 1) - lambda(stepIndex)
        let phi = expm1(-h)
        let base = sample * (sigma / coefficients(stepIndex).sigma) - current * (alpha * phi)
        guard order == 2, let prior else { return base }
        let ratio = (lambda(stepIndex - 1) - lambda(stepIndex)) / h
        return base - (prior - current) / ratio * (alpha * phi * 0.5)
    }

    private func correct(current: MLXArray, lastSample: MLXArray, latest: MLXArray) -> MLXArray {
        let (alpha, sigma) = coefficients(stepIndex)
        let h = lambda(stepIndex) - lambda(stepIndex - 1)
        let phi = expm1(-h)
        let base = lastSample * (sigma / coefficients(stepIndex - 1).sigma) - latest * (alpha * phi)
        let delta = current - latest
        guard previousOrder == 2, let olderOutput else { return base - delta * (alpha * phi * 0.5) }
        let ratio = (lambda(stepIndex - 2) - lambda(stepIndex - 1)) / h
        let phi2 = phi / -h - 1
        let b0 = phi2 / phi
        let phi3 = phi2 / -h - 0.5
        let b1 = phi3 * 2 / phi
        let rho0 = (b1 - b0) / (ratio - 1)
        let rho1 = b0 - rho0
        let previousDelta = (olderOutput - latest) / ratio
        return base - (previousDelta * rho0 + delta * rho1) * (alpha * phi)
    }
}

package struct PaintGuidance {
    private let scale: MLXArray
    private let rows: Int

    package init(guidance: Float, azimuths: [Float]) throws {
        guard guidance.isFinite, !azimuths.isEmpty, azimuths.allSatisfy({ $0.isFinite }) else {
            throw RuntimeError.invalidInput("Invalid Paint CFG input")
        }
        let cameras = azimuths.map { azimuth -> Float in
            if 0 <= azimuth && azimuth < 90 { return azimuth / 90 + 1 }
            if 90 <= azimuth && azimuth < 330 { return 2 }
            return -azimuth / 90 + 5
        }
        rows = cameras.count * 2
        scale = guidance * MLXArray(cameras + cameras).asType(.float16).reshaped(rows, 1, 1, 1)
    }

    package func combine(_ prediction: MLXArray) throws -> MLXArray {
        guard prediction.ndim == 4, prediction.dim(0) == 3 * rows, prediction.dtype == .float16 else {
            throw RuntimeError.invalidInput("Expected three FP16 Paint CFG branches")
        }
        let parts = MLX.split(prediction, parts: 3, axis: 0)
        let unconditioned = parts[0], reference = parts[1], full = parts[2]
        let value = unconditioned + scale * (reference - unconditioned)
        return value + scale * (full - reference)
    }
}
