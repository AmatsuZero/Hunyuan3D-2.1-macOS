# Paint baseline drift: checkpoint-level audit

Date: 2026-12-31 18:59 CST
Classification: **Verified** for the preserved tensor comparison; **Hypothesis** for the underlying source/build cause.

## Scope

This stage re-ran the comparison from preserved raw tensors instead of relying only on the earlier summary receipt. The historical exact dense baseline is:

- `experiments/apple-mobile-runtime/evidence/paint-engine-matched-q8-20261231.cTSBc9/mac-aloe-dense/`
- historical trajectory SHA-256: `045482094ee50a5ff6ece6b31d487a9de967732255d1b6a18549a326224e040d`

The current dense GPU replay was copied from `/private/tmp/paint-dense-current-gpu-20261231/output/` into the UUID evidence directory so the comparison is reconstructible after temporary files disappear.

## Checkpoint result

- **Verified**: `model_input` differs numerically but remains inside the gate: NRMSE `0.0012377298`, cosine `0.9999992340`.
- **Verified**: `paint_dino` differs numerically but remains inside the gate: NRMSE `0.0039901428`, cosine `0.9999920394`.
- **Verified**: the observed Inner UNet checkpoints through `up_3_1_0` remain inside the gate.
- **Verified**: the first strict condition failure is `up_3_2_0`: NRMSE `0.0108891388`, cosine `0.9999407139`.
- **Verified**: the first strict trajectory failure is `guided_11`: NRMSE `0.0106541551`, cosine `0.9999432499`.
- **Verified**: later drift grows through `guided_14`; maximum trajectory NRMSE is `0.0213060637`, minimum cosine `0.9997730097`.
- **Verified**: final latent NRMSE/cosine are `0.0069176562` / `0.9999760742`.
- **Verified**: current dense and historical initial latent channels are bitwise identical.

This narrows the first preserved strict mismatch to the final observed `up_3_2_0` checkpoint and the following guided replay at `guided_11`. It does not prove whether the cause is a kernel, MLX/Metal math mode, source revision, or an earlier unobserved tensor inside that block.

## Reproduction evidence

- Full comparison: `experiments/apple-mobile-runtime/evidence/paint-baseline-checkpoint-audit-A39F2C21-4525-4D92-B805-624F664A19EE/historical-vs-current.json`
- Machine-readable summary: `experiments/apple-mobile-runtime/evidence/paint-baseline-checkpoint-audit-A39F2C21-4525-4D92-B805-624F664A19EE/summary.json`
- Current copied raw tensors: `experiments/apple-mobile-runtime/evidence/paint-baseline-checkpoint-audit-A39F2C21-4525-4D92-B805-624F664A19EE/current-dense-output/`
- Current raw tensor hashes: `experiments/apple-mobile-runtime/evidence/paint-baseline-checkpoint-audit-A39F2C21-4525-4D92-B805-624F664A19EE/current-dense-output.sha256`
- Reproduction command: `experiments/apple-mobile-runtime/evidence/paint-baseline-checkpoint-audit-A39F2C21-4525-4D92-B805-624F664A19EE/repro-command.sh`

The q8 profile remains **Verified opt-in only**; this audit does not authorize it as the default Quality policy. No model weights, macOS default Python/MLX entry, or prior evidence were modified or deleted.
