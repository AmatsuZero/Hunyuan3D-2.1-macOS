# q8 affine bundle audit

## Scope

This read-only audit checks the two q8 payloads used by the matched Paint profile without creating an MLX device. It validates the Bundle v2 storage contract and reconstructs sampled matrices using the MLX affine dequantization rule.

The raw receipts are [DINO q8](../../../experiments/apple-mobile-runtime/evidence/affine-bundle-audit-20261231/dino-giant-q8.json) and [Paint Inner q8](../../../experiments/apple-mobile-runtime/evidence/affine-bundle-audit-20261231/paint-inner-q8.json). The executable is [audit_affine_bundle.py](../../../experiments/apple-mobile-runtime/quantization/audit_affine_bundle.py).

## Results

| Payload | Packed matrices | Layout | Sampled reconstruction |
| --- | ---: | --- | --- |
| DINOv2-Giant q8 | 240 | `uint32`, affine q8, group size 64, FP16 scales/biases | Verified |
| Paint Inner UNet q8 | 480 | `uint32`, affine q8, group size 64, FP16 scales/biases | Verified |

For every packed matrix, the audit verified the source key, packed width, sidecar shape, dtype and `q * scale + bias` reconstruction layout. No invalid matrix or missing sidecar was found.

The five sampled DINO matrices reconstructed against the source FP16 weights with cosine `0.999977–0.999985` and NRMSE `0.00554–0.00671`. The five sampled Inner UNet matrices reconstructed with cosine `0.999984–0.999986` and NRMSE `0.00536–0.00568`. These are expected q8 approximation errors, not evidence of a malformed payload.

## Conclusion

**Verified.** The current q8 payloads are internally consistent with the Bundle v2 affine contract and MLX's low-bit packing order. This removes bundle metadata, group-size, sidecar orientation and low-bit unpacking as the primary explanation for the Paint trajectory failure.

The remaining quality investigation should compare actual runtime outputs at the DINO hidden/projector boundary and the first Inner UNet guided branch. A GPU-visible macOS replay is still required for that step. The current Codex shell returns `No Metal device available`, so no claim of Swift-vs-Python operator parity is made here.

## Classification

- Bundle layout and hashes: **Verified**
- Sampled affine reconstruction: **Verified**
- End-to-end q8 Paint quality: **Failed existing gate**, independent of this audit
- GPU runtime operator parity from the current shell: **Blocked**
