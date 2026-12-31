# Paint GPU-visible replay and baseline drift (2026-12-31)

## Classification

**Verified** for the GPU-visible macOS runs in this document. The source-level cause of the preserved-baseline drift remains **Hypothesis / open**.

## Scope

The replay used the fixed Aloe fixture from the matched-q8 evidence set and the current checkout at `38372c6d0dba911348ef4b8f7b8fa728c6289b13`. The Swift dependency was `mlx-swift` `0.33.1` at revision `4838dd67987ffb10bfa75005cdf5f8766171d3e8`. The model files and the fixture were read-only.

The regular Codex shell reported `No Metal device available`. A bounded elevated local process obtained `Device(gpu, 0)` and completed both dense and q8 replays. This proves the earlier no-device result is a shell boundary on this host, not a missing GPU.

## Fresh replay results

| Run | MLX peak | Released physical footprint | Reproducibility | Strict trajectory gate |
| --- | ---: | ---: | --- | --- |
| Dense, current HEAD, Debug resource-mode build | 2,649,447,728 B | 744,244,664 B | Two fresh dense runs were bitwise identical | Compared with preserved baseline, first failing item `guided_11`, max NRMSE `0.0213061`, min cosine `0.9997730` |
| Dense, current HEAD, Release resource-mode build | 2,649,447,728 B | 632,341,872 B | Same trajectory as the current Release replay | Same `guided_11` drift |
| Dense, current HEAD, Release normal Metal compilation | 2,649,447,728 B | 631,850,352 B | Same trajectory as the resource-mode build | Same `guided_11` drift |
| q8, current HEAD, Release resource-mode build | 2,649,447,734 B | 632,145,384 B | Stable for the replay | Dense-vs-q8 max NRMSE `0.0467465`, min cosine `0.9989071` |

Raw telemetry, stderr, output hashes and comparator JSON are kept in
`experiments/apple-mobile-runtime/evidence/paint-engine-current-gpu-replay-20261231.json`,
`experiments/apple-mobile-runtime/evidence/paint-engine-dense-current-gpu-replay-20261231.*`,
`experiments/apple-mobile-runtime/evidence/paint-engine-dense-current-release-gpu-replay-20261231.*`,
`experiments/apple-mobile-runtime/evidence/paint-engine-dense-current-default-release-gpu-replay-20261231.*`, and
`experiments/apple-mobile-runtime/evidence/paint-engine-q8-gpu-replay-20261231.*`.

## Interpretation

The current binary is deterministic for the fixed fixture. Changing Debug to Release does not change the result. Switching between external AOT resource mode and normal Metal compilation also does not change the result. The q8 candidate still fails the strict trajectory gate, but the dense control fails against the preserved exact baseline at the same late step. Therefore the current evidence does not justify attributing the entire failure to affine q8 packing or to the current Metal resource packaging.

The next replay must identify the difference between the preserved exact baseline and the current source/build inputs before changing the default Quality policy. The first available checkpoints remain `model_input`, `paint_dino`, and the first Inner UNet guided branch. q8 remains opt-in and outside the default Quality path.
