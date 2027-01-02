import Foundation
import Metal
import MLX
import MLXNN

public enum RuntimeError: Error {
    case missingTensor(String)
    case missingRasterizer
    case invalidInput(String)
}

public struct ModelWeights {
    private let tensors: [String: MLXArray]
    private let affineBits: Int?
    private let prefix: String
    private let fusedDenseBias: Bool

    public init(safetensors url: URL, affineBits: Int? = nil) throws {
        if let affineBits, affineBits != 4 && affineBits != 8 {
            throw RuntimeError.invalidInput("Expected affine q4 or q8 weights")
        }
        tensors = try loadArrays(url: url)
        self.affineBits = affineBits
        prefix = ""
        fusedDenseBias = false
    }

    init(tensors: [String: MLXArray], affineBits: Int? = nil, fusedDenseBias: Bool = false) {
        self.init(tensors: tensors, affineBits: affineBits, prefix: "", fusedDenseBias: fusedDenseBias)
    }

    private init(tensors: [String: MLXArray], affineBits: Int?, prefix: String, fusedDenseBias: Bool) {
        self.tensors = tensors
        self.affineBits = affineBits
        self.prefix = prefix
        self.fusedDenseBias = fusedDenseBias
    }

    func scoped(to component: String) -> ModelWeights {
        ModelWeights(tensors: tensors, affineBits: affineBits, prefix: prefix + component + ".",
                     fusedDenseBias: fusedDenseBias)
    }

    func retaining(prefixes: [String]) -> ModelWeights {
        ModelWeights(tensors: tensors.filter { key, _ in prefixes.contains { key.hasPrefix($0) } },
                     affineBits: affineBits, prefix: prefix, fusedDenseBias: fusedDenseBias)
    }

    private func value(_ name: String) -> MLXArray? {
        tensors[prefix + name]
    }

    public func tensor(_ name: String) throws -> MLXArray {
        guard let value = value(name) else { throw RuntimeError.missingTensor(prefix + name) }
        return value
    }

    func linear(_ name: String, _ x: MLXArray) throws -> MLXArray {
        let weight = try tensor(name + ".weight")
        let y: MLXArray
        if weight.dtype == .uint32 {
            let scales = try tensor(name + ".scales")
            let offsets = try tensor(name + ".biases")
            let groupSize = 64
            let width = x.dim(-1)
            guard let bits = affineBits, weight.ndim == 2, width % groupSize == 0,
                  weight.dim(1) == width * bits / 32,
                  scales.shape == [weight.dim(0), width / groupSize],
                  offsets.shape == scales.shape, offsets.dtype == scales.dtype,
                  scales.dtype == .float16 else {
                throw RuntimeError.invalidInput("Invalid affine weight layout for \(name)")
            }
            y = quantizedMM(x, weight, scales: scales, biases: offsets, groupSize: groupSize, bits: bits)
        } else {
            guard value(name + ".scales") == nil, value(name + ".biases") == nil else {
                throw RuntimeError.invalidInput("Affine sidecars for dense weight \(name)")
            }
            if fusedDenseBias, let bias = value(name + ".bias") {
                return addMM(bias, x, weight.T)
            }
            y = matmul(x, weight.T)
        }
        guard let bias = value(name + ".bias") else { return y }
        return y + bias
    }

    func norm(_ name: String, _ x: MLXArray, eps: Float) throws -> MLXArray {
        try MLXFast.layerNorm(x, weight: tensor(name + ".weight"), bias: tensor(name + ".bias"), eps: eps)
    }
}

public func loadRasterizer(device: any MTLDevice) throws -> any MTLLibrary {
    #if os(macOS) || (os(iOS) && !targetEnvironment(simulator))
    #if os(macOS)
    let tag = "macos"
    #else
    let tag = "ios"
    #endif
    guard let url = Bundle.module.url(forResource: "rasterizer-" + tag,
                                      withExtension: "metallib", subdirectory: "Resources") else {
        throw RuntimeError.missingRasterizer
    }
    return try device.makeLibrary(URL: url)
    #elseif os(iOS) && targetEnvironment(simulator)
    throw RuntimeError.invalidInput("Rasterizer execution requires a physical iOS device")
    #else
    throw RuntimeError.invalidInput("Rasterizer execution is unavailable on this platform")
    #endif
}

/// Load the AOT library containing Paint condition, GELU, RoPE and raster kernels.
/// The generated `default.metallib` is intentionally a build artifact and is not
/// committed to source control. See Hunyuan3DKit/README.md for the build command.
///
/// Check the bundle root directly before `Bundle.module.url(forResource:)` because
/// CFBundle searches `Resources/` ahead of the root on flat iOS bundles, allowing a
/// stale ignored `Sources/Hunyuan3DKit/Resources/default.metallib` to shadow the
/// target-SDK `-fno-fast-math` AOT library injected at the bundle root.
func loadPaintKernelLibrary(device: any MTLDevice) throws -> any MTLLibrary {
    let rootURL = Bundle.module.bundleURL.appendingPathComponent("default.metallib")
    let url = FileManager.default.fileExists(atPath: rootURL.path)
        ? rootURL
        : Bundle.module.url(forResource: "default", withExtension: "metallib")
            ?? Bundle.module.url(forResource: "default", withExtension: "metallib", subdirectory: "Resources")
    guard let url else {
        throw RuntimeError.missingRasterizer
    }
    return try device.makeLibrary(URL: url)
}

func headLayout(_ x: MLXArray, heads: Int) -> MLXArray {
    x.reshaped(x.dim(0), x.dim(1), heads, -1).transposed(0, 2, 1, 3)
}

func attention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
    MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v,
                                     scale: 1 / sqrt(Float(q.dim(-1))), mask: nil)
        .transposed(0, 2, 1, 3).reshaped(q.dim(0), q.dim(2), -1)
}

public enum ShapeExpertRows: String, Sendable {
    case fixed
    case compact
}

public struct ShapeMoEBlock {
    public let weights: ModelWeights
    public let heads: Int
    public let experts: Int
    public let topK: Int
    private let useMoE: Bool

    public init(weights: ModelWeights, heads: Int, experts: Int = 8, topK: Int = 2, useMoE: Bool = true) {
        self.weights = weights
        self.heads = heads
        self.experts = experts
        self.topK = topK
        self.useMoE = useMoE
    }

    private func attend(_ prefix: String, _ x: MLXArray, context: MLXArray?) throws -> MLXArray {
        let source = context ?? x
        let q = try weights.linear(prefix + ".to_q", x)
        let k = try weights.linear(prefix + ".to_k", source)
        let v = try weights.linear(prefix + ".to_v", source)
        let parts = context == nil ? 3 : 2
        let joined = concatenated(context == nil ? [q, k, v] : [k, v], axis: -1)
        let fused = joined.reshaped(source.dim(0), source.dim(1), heads, -1)
        let splitHeads = MLX.split(fused, parts: parts, axis: -1)
        let qHeads = context == nil ? splitHeads[0].transposed(0, 2, 1, 3) : headLayout(q, heads: heads)
        let kHeads = splitHeads[parts - 2].transposed(0, 2, 1, 3)
        let vHeads = splitHeads[parts - 1].transposed(0, 2, 1, 3)
        let qNorm = try MLXFast.rmsNorm(qHeads, weight: weights.tensor(prefix + ".q_norm.weight"), eps: 1e-5)
        let kNorm = try MLXFast.rmsNorm(kHeads, weight: weights.tensor(prefix + ".k_norm.weight"), eps: 1e-5)
        return try weights.linear(prefix + ".out_proj", attention(qNorm, kNorm, vHeads))
    }

    private func expert(_ name: String, _ x: MLXArray) throws -> MLXArray {
        try weights.linear(name + ".proj_out", gelu(weights.linear(name + ".proj_in", x)))
    }

    private func mixture(_ x: MLXArray, expertRows: ShapeExpertRows) throws -> MLXArray {
        let width = x.dim(-1)
        let tokens = x.reshaped(-1, width)
        let count = tokens.dim(0)
        let slots = count * topK
        guard expertRows == .fixed || slots > 0 else {
            throw RuntimeError.invalidInput("Compact Shape expert routing requires at least one token")
        }
        let capacity = min(max(Int(ceil(Double(slots) / Double(experts) * 2.5 / 128)) * 128, 128), slots)
        let scores = softmax(matmul(tokens, try weights.tensor("moe.gate.weight").T), axis: -1)
        let indices = argPartition(-scores, kth: topK, axis: -1)[0..., ..<topK]
        let flatExperts = indices.flattened()
        let probabilities = takeAlong(scores, indices, axis: -1).reshaped(-1, 1)
        let tokenIDs = repeated(arange(count, dtype: .int32), count: topK, axis: 0)
        let permutation = argSort(flatExperts, axis: 0)
        let sortedExperts = flatExperts[permutation]
        let oneHot = equal(sortedExperts.expandedDimensions(axis: 1), arange(experts, dtype: .int32))
        let counts = cumsum(oneHot.asType(.int32), axis: 0)
        let ranks = takeAlong(counts, sortedExperts.expandedDimensions(axis: 1), axis: 1).flattened() - 1
        let valid = less(ranks, capacity)
        let expertSizes: [Int]
        if expertRows == .compact {
            // Copy only the final per-expert counts. The rank and capacity rules are shared.
            expertSizes = counts[slots - 1].asArray(Int32.self).map { min(Int($0), capacity) }
        } else {
            expertSizes = Array(repeating: capacity, count: experts)
        }
        let expertOffsets = expertSizes.reduce(into: [0]) { offsets, size in
            offsets.append(offsets[offsets.count - 1] + size)
        }
        let tableSize = expertOffsets[experts]
        let startRows = expertRows == .compact
            ? MLXArray(expertOffsets.dropLast().map(Int32.init))[sortedExperts]
            : sortedExperts * capacity
        let positions = which(valid, startRows + ranks, tableSize)
        let tokenTable = putAlong(zeros([tableSize + 1], dtype: .int32), positions,
                                  values: tokenIDs[permutation], axis: 0)
        let rows = tokens[tokenTable]
        let outputs = try (0..<experts).compactMap { index -> MLXArray? in
            let start = expertOffsets[index]
            let end = expertOffsets[index + 1]
            guard start < end else { return nil }
            return try expert("moe.experts.\(index)", rows[start..<end])
        }
        let gathered = concatenated(outputs, axis: 0)[minimum(positions, tableSize - 1)]
        let factors = probabilities[permutation] * valid.expandedDimensions(axis: 1).asType(x.dtype)
        let combined = (gathered * factors)[argSort(permutation, axis: 0)]
        let routed = MLX.sum(combined.reshaped(count, topK, width), axis: 1)
        return try (routed + expert("moe.shared_experts", tokens)).reshaped(x.shape)
    }

    public func callAsFunction(_ hidden: MLXArray, condition: MLXArray, skip: MLXArray?) throws -> MLXArray {
        try forward(hidden, condition: condition, skip: skip, expertRows: .fixed)
    }

    package func forward(_ hidden: MLXArray, condition: MLXArray, skip: MLXArray?,
                         expertRows: ShapeExpertRows) throws -> MLXArray {
        guard hidden.ndim == 3, skip == nil || hidden.shape == skip?.shape, condition.ndim == 3,
              hidden.dim(0) == condition.dim(0), heads > 0, hidden.dim(-1) % heads == 0,
              !useMoE || (topK > 0 && topK < experts) else {
            throw RuntimeError.invalidInput("Shape block dimensions")
        }
        var x = hidden
        if let skip {
            let joined = concatenated([skip, hidden], axis: -1)
            x = try weights.norm("skip_norm", weights.linear("skip_linear", joined), eps: 1e-6)
        }
        x = try x + attend("attn1", weights.norm("norm1", x, eps: 1e-6), context: nil)
        x = try x + attend("attn2", weights.norm("norm2", x, eps: 1e-6), context: condition)
        let normalized = try weights.norm("norm3", x, eps: 1e-6)
        if useMoE {
            return try x + mixture(normalized, expertRows: expertRows)
        }
        return try x + weights.linear("mlp.fc2", gelu(weights.linear("mlp.fc1", normalized)))
    }
}

package typealias PaintAttentionQKV = (q: MLXArray, k: MLXArray, v: MLXArray)
package typealias PaintSelfAttentionQKV = (albedo: PaintAttentionQKV, material: PaintAttentionQKV)
package typealias PaintReferenceMultiviewDeltas = (reference: MLXArray?, multiview: MLXArray?)

public struct PaintTransformerBlock {
    public let weights: ModelWeights
    public let heads: Int

    public init(weights: ModelWeights, heads: Int) {
        self.weights = weights
        self.heads = heads
    }

    private func norm(_ n: Int, _ x: MLXArray) throws -> MLXArray {
        try weights.norm("norm\(n)", x, eps: 1e-5)
    }

    private func projection(_ prefix: String, _ name: String, _ x: MLXArray, suffix: String = "") throws -> MLXArray {
        try weights.linear(prefix + "_to_" + name + suffix, x)
    }

    private func attend(_ prefix: String, _ q: MLXArray, _ kv: MLXArray, suffix: String = "",
                        rotary: (cos: MLXArray, sin: MLXArray)? = nil,
                        substituteQKV: PaintAttentionQKV? = nil,
                        diagnostic: ((String, MLXArray) -> Void)? = nil) throws -> MLXArray {
        let qProjected = try projection(prefix, "q", q, suffix: suffix)
        let kProjected = try projection(prefix, "k", kv, suffix: suffix)
        let vProjected = try projection(prefix, "v", kv, suffix: suffix)
        diagnostic?("q", qProjected)
        diagnostic?("k", kProjected)
        diagnostic?("v", vProjected)
        let consumed = substituteQKV ?? (q: qProjected, k: kProjected, v: vProjected)
        if substituteQKV != nil {
            guard consumed.q.shape == qProjected.shape, consumed.q.dtype == qProjected.dtype,
                  consumed.k.shape == kProjected.shape, consumed.k.dtype == kProjected.dtype,
                  consumed.v.shape == vProjected.shape, consumed.v.dtype == vProjected.dtype else {
                throw RuntimeError.invalidInput("Invalid Paint self-attention Q/K/V donor shape or dtype")
            }
            diagnostic?("q_consumed", consumed.q)
            diagnostic?("k_consumed", consumed.k)
            diagnostic?("v_consumed", consumed.v)
        }
        var qHeads = headLayout(consumed.q, heads: heads)
        var kHeads = headLayout(consumed.k, heads: heads)
        let v = headLayout(consumed.v, heads: heads)
        if let rotary {
            qHeads = rotate(qHeads, cos: rotary.cos, sin: rotary.sin)
            kHeads = rotate(kHeads, cos: rotary.cos, sin: rotary.sin)
            diagnostic?("q_rotary", qHeads)
            diagnostic?("k_rotary", kHeads)
        }
        let attended = attention(qHeads, kHeads, v)
        diagnostic?("attention", attended)
        let output = try projection(prefix, "out", attended, suffix: suffix)
        diagnostic?("out", output)
        return output
    }

    private func rotate(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let pairs = x.reshaped(x.dim(0), heads, x.dim(2), -1, 2)
        let rotated = stacked([-pairs[.ellipsis, 1], pairs[.ellipsis, 0]], axis: -1).reshaped(x.shape)
        return (x.asType(.float32) * cos.expandedDimensions(axis: 1)
                + rotated.asType(.float32) * sin.expandedDimensions(axis: 1)).asType(x.dtype)
    }

    private func feedForward(_ x: MLXArray, referenceGelu: ReferenceGelu? = nil,
                             diagnostic: ((String, MLXArray) -> Void)? = nil) throws -> MLXArray {
        let normalized = try norm(3, x)
        diagnostic?("norm3", normalized)
        let ff = try weights.linear("ff_proj", normalized)
        let parts = MLX.split(ff, parts: 2, axis: -1)
        let output: MLXArray
        if let referenceGelu {
            output = try weights.linear("ff_out", parts[0] * referenceGelu.apply(ff))
        } else {
            output = try weights.linear("ff_out", parts[0] * gelu(parts[1]))
        }
        diagnostic?("feed_forward_delta", output)
        return output
    }

    func writeReference(_ hidden: MLXArray, text: MLXArray,
                        referenceGelu: ReferenceGelu?) throws -> (output: MLXArray, cache: MLXArray) {
        let normalized = try norm(1, hidden)
        var result = try attend("attn1", normalized, normalized) + hidden
        result = try attend("attn2", norm(2, result), text) + result
        return (try feedForward(result, referenceGelu: referenceGelu) + result, normalized)
    }

    private func referenceAttention(_ albedo: MLXArray, reference: MLXArray,
                                    batch: Int, views: Int, sequence: Int, width: Int,
                                    diagnostic: ((String, MLXArray) -> Void)? = nil) throws -> MLXArray {
        let q = try projection("attn_ref", "q", albedo.reshaped(batch, views * sequence, width))
        let k = try projection("attn_ref", "k", reference)
        let vA = try projection("attn_ref", "v", reference)
        let vM = try projection("attn_ref", "v", reference, suffix: "_mr")
        diagnostic?("reference_input", reference)
        diagnostic?("reference_q", q)
        diagnostic?("reference_k", k)
        diagnostic?("reference_albedo_v", vA)
        diagnostic?("reference_material_v", vM)
        let joined = concatenated([vA, vM], axis: -1).reshaped(batch, reference.dim(1), heads, -1)
        let values = MLX.split(joined, parts: 2, axis: -1)
        let outputs = try values.enumerated().map { index, value in
            let output = attention(headLayout(q, heads: heads), headLayout(k, heads: heads),
                                   value.transposed(0, 2, 1, 3))
            let projected = try projection("attn_ref", "out", output, suffix: index == 0 ? "" : "_mr")
            if let diagnostic {
                let path = index == 0 ? "reference_albedo" : "reference_material"
                diagnostic(path + "_sdpa", output)
                diagnostic(path + "_out", projected)
            }
            return projected.reshaped(batch, 1, views, sequence, width)
        }
        return concatenated(outputs, axis: 1)
    }

    public func callAsFunction(
        _ hidden: MLXArray, text: MLXArray, reference: MLXArray, dino: MLXArray, views: Int,
        referenceScale: Float = 1, multiviewScale: Float = 1,
        rotary: (cos: MLXArray, sin: MLXArray)? = nil
    ) throws -> MLXArray {
        try forward(hidden, text: text, reference: reference, dino: dino, views: views,
                    referenceScale: referenceScale, multiviewScale: multiviewScale,
                    rotary: rotary, referenceScales: nil)
    }

    func forward(
        _ hidden: MLXArray, text: MLXArray, reference: MLXArray, dino: MLXArray, views: Int,
        referenceScale: Float = 1, multiviewScale: Float = 1,
        rotary: (cos: MLXArray, sin: MLXArray)?, referenceScales: MLXArray?,
        substituteSelfAttentionQKV: PaintSelfAttentionQKV? = nil,
        substituteReferenceMultiviewDeltas: PaintReferenceMultiviewDeltas? = nil,
        traceReferenceMultiview: Bool = false,
        diagnostic: ((String, MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        guard hidden.ndim == 3, views > 0, heads > 0, hidden.dim(0) % (2 * views) == 0,
              hidden.dim(-1) % heads == 0 else {
            throw RuntimeError.invalidInput("Paint block dimensions")
        }
        let rows = hidden.dim(0), seq = hidden.dim(1), width = hidden.dim(2)
        let batch = rows / (2 * views)
        let normalized = try norm(1, hidden)
        diagnostic?("norm1", normalized)
        let materials = normalized.reshaped(batch, 2, views, seq, width)
        let albedo = materials[0..., 0].reshaped(batch * views, seq, width)
        let mr = materials[0..., 1].reshaped(batch * views, seq, width)
        diagnostic?("self_albedo_input", albedo)
        diagnostic?("self_material_input", mr)
        let selfA = try attend("attn1", albedo, albedo,
                               substituteQKV: substituteSelfAttentionQKV?.albedo,
                               diagnostic: diagnostic.map { callback in
                                   { label, value in callback("self_albedo_" + label, value) }
                               }).reshaped(batch, 1, views, seq, width)
        let selfM = try attend("attn1", mr, mr, suffix: "_mr",
                               substituteQKV: substituteSelfAttentionQKV?.material,
                               diagnostic: diagnostic.map { callback in
                                   { label, value in callback("self_material_" + label, value) }
                               }).reshaped(batch, 1, views, seq, width)
        let selfDelta = concatenated([selfA, selfM], axis: 1).reshaped(hidden.shape)
        diagnostic?("self_attention_delta", selfDelta)
        var x = hidden + selfDelta
        diagnostic?("self_attention", x)

        let refOutput = try referenceAttention(albedo, reference: reference, batch: batch,
                                               views: views, sequence: seq, width: width,
                                               diagnostic: traceReferenceMultiview ? diagnostic : nil)
        let referenceDelta: MLXArray
        if let referenceScales {
            guard referenceScales.shape == [batch], referenceScales.dtype == hidden.dtype else {
                throw RuntimeError.invalidInput("Paint block reference scales")
            }
            referenceDelta = (referenceScales.reshaped(batch, 1, 1, 1, 1) * refOutput).reshaped(hidden.shape)
        } else {
            referenceDelta = referenceScale * refOutput.reshaped(hidden.shape)
        }
        diagnostic?("reference_attention_delta", referenceDelta)
        if let donor = substituteReferenceMultiviewDeltas?.reference {
            guard donor.shape == referenceDelta.shape, donor.dtype == referenceDelta.dtype else {
                throw RuntimeError.invalidInput("Invalid first Reference attention delta donor shape or dtype")
            }
            diagnostic?("reference_attention_delta_consumed", donor)
            x = donor + x
        } else {
            x = referenceDelta + x
        }
        diagnostic?("reference_attention", x)

        let mv = normalized.reshaped(batch * 2, views * seq, width)
        let mvDiagnostic: ((String, MLXArray) -> Void)? = traceReferenceMultiview ? diagnostic.map { callback in
            { label, value in
                callback("multiview_" + (label == "attention" ? "sdpa" : label), value)
            }
        } : nil
        let multiviewDelta = try multiviewScale * attend("attn_mv", mv, mv, rotary: rotary,
                                                        diagnostic: mvDiagnostic).reshaped(hidden.shape)
        diagnostic?("multiview_attention_delta", multiviewDelta)
        if let donor = substituteReferenceMultiviewDeltas?.multiview {
            guard donor.shape == multiviewDelta.shape, donor.dtype == multiviewDelta.dtype else {
                throw RuntimeError.invalidInput("Invalid first Multiview attention delta donor shape or dtype")
            }
            diagnostic?("multiview_attention_delta_consumed", donor)
            x = donor + x
        } else {
            x = multiviewDelta + x
        }
        diagnostic?("multiview_attention", x)
        let normText = try norm(2, x)
        diagnostic?("norm2", normText)
        let textDelta = try attend("attn2", normText, text)
        diagnostic?("text_attention_delta", textDelta)
        x = textDelta + x
        diagnostic?("text_attention", x)
        let expanded = repeated(dino.expandedDimensions(axis: 1), count: 2 * views, axis: 1)
            .reshaped(rows, dino.dim(1), dino.dim(2))
        let dinoDelta = try attend("attn_dino", normText, expanded)
        diagnostic?("dino_attention_delta", dinoDelta)
        x = dinoDelta + x
        diagnostic?("dino_attention", x)
        let ffDelta = try feedForward(x, diagnostic: diagnostic)
        let output = ffDelta + x
        diagnostic?("feed_forward", output)
        return output
    }
}
