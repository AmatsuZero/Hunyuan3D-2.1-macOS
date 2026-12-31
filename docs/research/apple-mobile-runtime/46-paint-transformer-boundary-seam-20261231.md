# Paint Transformer Boundary Seam — 2026-12-31

## 结论

- **Verified**：`PaintTransformerBlock` now exposes default-off diagnostic callbacks for `norm2`, `norm3`, each residual-before delta (`self_attention_delta`, `reference_attention_delta`, `multiview_attention_delta`, `text_attention_delta`, `dino_attention_delta`) and `feed_forward_delta`.
- **Verified**：when the diagnostic callback is `nil`, the existing Quality execution path remains structurally equivalent; the change only names intermediate arrays that were already computed and reports them when requested.
- **Verified**：macOS `BlockParity` rebuilt from the current source with Xcode 27.3 and the cached `mlx-swift 0.33.1` / `swift-numerics` checkouts. The build exited `0` and produced a fresh binary SHA-256 receipt.
- **Verified**：the iOS 17 `MemoryProbeIncreased` unsigned build completed from the same source and injected the existing AOT `default.metallib`; the injected resource hash matches the source AOT input.
- **Verified**：the app was manually signed with the already approved personal development profile, passed `codesign --verify --strict --deep`, installed on the connected iPhone 16 Pro Max, and started a new UUID-scoped `paint-engine` replay.
- **Hypothesis**：the first strict historical dense mismatch is narrowed to the `up_3_2_0` transformer interior, but no individual attention branch, feed-forward projection, or GELU has been proven as the root cause.

## Scope and safety

This seam does not change the macOS default Python/MLX entry point, model weights, minimum OS versions, q8 policy, or App Store validation behavior. Diagnostic callbacks remain internal and default off. Generated `.metallib`, signed apps, raw telemetry and model assets remain outside Git-tracked source.

## Rebuild evidence

- macOS BlockParity: `experiments/apple-mobile-runtime/evidence/paint-transformer-boundary-seam-6852436E-D822-473E-A088-2E7F3C6BB564/`
- iOS 17 unsigned build: `experiments/apple-mobile-runtime/evidence/paint-transformer-ios-build-290A06B3-43CA-473B-A0F2-A05F7CF24E61/`
- manual signing and installation: `experiments/apple-mobile-runtime/evidence/paint-transformer-device-sign-local-97946AF5-19EA-4D5B-8A2D-0C1916EE6C92/`

The direct signed Xcode attempt that failed while signing the SwiftPM resource bundle is also retained under `paint-transformer-device-FF60713F-4AAF-41E9-865B-24738D041972/`; the manual signing route is the same route already used by the accepted current-source replay.

## Current device replay

A new device run is active under the `paint-transformer-device-sign-local-97946AF5-19EA-4D5B-8A2D-0C1916EE6C92/replay-D7B7B34D-B0F7-44FA-A328-6E6761701233/` directory. Until `receipt.json` is pulled and checked, this is **Documented** as an active run, not a new acceptance result. The earlier current-source replay remains the authoritative **Verified** device result.

## Next gate

After the active receipt is collected, compare its structure, PBR, coverage, trajectory and output hashes against the preserved current-source reference. If it completes, update Issue #8/#13, Project #1 and Milestone #8 with the exact UUID and keep #13 `In Progress` until strict dense parity is resolved.

## Active replay result

- **Verified**: run `D7B7B34D-B0F7-44FA-A328-6E6761701233` completed on the iPhone 16 Pro Max from the manually signed current-source app. `receipt.json` reports `status=success`, `reason=completed`.
- **Verified**: the replay ran for `1094.6219925` seconds with 21,893 telemetry samples. Sampled XNU peak was `2605.7519607543945 MiB`, MLX peak was `2341.549699783325 MiB`, and the final released MLX cache was `0 MiB`; the final thermal state was `serious`.
- **Verified**: conditions tensors matched the prior current-source replay bitwise for every key, including `model_input`, `paint_dino`, and all observed Inner UNet checkpoints. The 15-step trajectory comparison passed all 75 tensor checks with max NRMSE `0.0` and minimum cosine `0.9999999999999998`.
- **Verified**: `paint.glb`, `albedo.rgb8`, `material.rgb8`, `coverage.u8`, and `diffusion-output.safetensors` matched the prior current-source replay byte-for-byte. The raw output and comparison receipts are preserved under the UUID directory above.
- **Documented**: this replay used the default-off seam as a control replay; it did not enable a per-operator callback, so it confirms behavior preservation but does not isolate the historical drift to a specific attention or feed-forward branch.
- **Hypothesis**: the historical dense baseline root cause remains unresolved inside the `up_3_2_0` transformer interior. The first strict historical trajectory mismatch remains `guided_11`.

## Stage synchronization

- **Verified**: GitHub Issue #8 comment `https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/8#issuecomment-8255656218` and Issue #13 comment `https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13#issuecomment-8255657226` record the control replay.
- **Verified**: Milestone #8 remains `open` with `3` open issues. Project #1 readback remains #8 `Done`, #13 `In Progress`, and #15/#16 `Blocked`.
- **Verified**: Wiki `Paint-Engine-Alpha.md` was pushed at commit `0cac16b`.
- **Verified**: a fresh macOS `BlockParity` rebuild from this source completed with `BUILD SUCCEEDED`; the binary SHA-256 is recorded under `Hunyuan3DKit/experiments/apple-mobile-runtime/evidence/paint-transformer-final-build-8F85707B-955E-4079-9EDF-8445BF23F0FB/`.
