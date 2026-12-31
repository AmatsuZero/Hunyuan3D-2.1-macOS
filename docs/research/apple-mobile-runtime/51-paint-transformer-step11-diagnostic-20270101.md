# Paint Transformer `step_11 / up_3_2_0` Diagnostic Capture — 2027-01-01

## 结论

- **Verified**：current-source macOS `BlockParity` 完成了一次 `step_11 / branch_0 / up_3_2_0` diagnostic replay，保存了 19 个内部张量、同轮 trajectory、构建日志和 Metal toolchain provenance。
- **Verified**：diagnostic run emitted 2,195 telemetry events; sampled MLX peak was `4707.599794387817 MiB`, sampled physical footprint peak was `4853.830940246582 MiB`, and the final released MLX cache was `0 MiB`.
- **Verified**：the raw internal tensor, trajectory and binary hashes are recorded below and the full UUID-scoped evidence remains outside Git.
- **Hypothesis**：this capture does not identify the historical dense drift root cause. The earlier historical diagnostic used a different step/input, so the two files are not a strict same-input operator comparison.

## Evidence

- UUID directory: `experiments/apple-mobile-runtime/evidence/paint-transformer-diagnostic-aa0a9f8e-727f-42a5-a8f4-56f60df02230/`
- Internal tensor: `diagnostic-step11-final/up-3-2-0.safetensors`
  - SHA-256: `ea28fcbb5692bceb3ef7d49ff28b8d7b8048d65d9c3da3ec20978f9e5d5881ae`
- Trajectory: `trajectory-step11.safetensors`
  - SHA-256: `3752f78817e291018fa87bbe8e6a8aedd781bd3a940444b0d2a1123a79c41b84`
- BlockParity binary: `BlockParity-macos`
  - SHA-256: `444d5b99ec4ea7708720e07aa09dbbd0e69dfc34fbea59d990df100152020315`
- Source provenance: `source=3d133db0387ebbbd74fc21ef0d5b436bf64fa5fc`, `mlx-swift 0.33.1` local checkout, MetalToolchain `v27.3.47.0`.

The original 661 MiB evidence directory is retained locally. A compressed archive was created at `/tmp/paint-transformer-diagnostic-aa0a9f8e-727f-42a5-a8f4-56f60df02230.tar.zst` with SHA-256 `d039e16eeeaa17af8623012e3bf974cf0c98f7a5a3d78f7479cc086cb4f6a123`. Google Drive upload is **Blocked** because the connected Drive OAuth token returned HTTP 401 `token_revoked`; no local evidence was deleted.

## Scope boundary

This is a capture and resource-safety checkpoint. It does not close Issue #13, does not change the default Quality policy, and does not justify changing q8 from **Documented / opt-in**. A strict root-cause claim still requires same-input historical/current checkpoint tensors in the order `model_input → paint_dino → first Inner UNet branch → transformer operator`.
