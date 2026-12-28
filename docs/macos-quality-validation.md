# macOS MLX Quality validation

`--execution-policy quality` evaluates deterministic Paint VAE encoding and decoding one view at a time. It loads a lean FP32 Reference UNet from the existing bundle. Shape, Paint precision, batched classifier-free guidance, and generation parameters match the default policy.

## Results on the 48 GiB Mac

**Verified** on Apple M5 Pro with macOS 27.3.1, Python 3.11.16, and MLX 0.32.4. The measured candidate is `71db3013dc0b918c16656099db9a674dc803236e`. The original CLI used for the default compatibility check is `54f20ee2efd057df602dc75bc2b14cb68a6300e4`.

| Input and policy order | Sampled physical peak (GiB) | Paint MLX peak (MiB) | Shape (s) | Paint (s) | End to end (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| robot, default → Quality | 17.61 → 12.73 | 17,435.1 → 11,427.8 | 90.26 → 102.08 | 97.39 → 85.93 | 202.52 → 202.71 |
| coffee, default → Quality | 16.57 → 12.57 | 17,435.1 → 11,427.8 | 62.02 → 62.36 | 65.84 → 64.93 | 146.01 → 143.47 |
| aloe, default → Quality | 16.77 → 12.46 | 17,435.1 → 11,427.8 | 61.54 → 61.60 | 66.12 → 64.72 | 141.89 → 140.61 |

Each pair matched the Shape and PBR GLB file digests, all 12 generated Paint PNGs, and embedded albedo and metallic-roughness textures. All four preview views matched pixel for pixel. Shape meshes were watertight in all six runs. The original robot CLI and candidate with the flag omitted passed the same comparisons. All four pairs matched input and foreground digests, generation settings, 12 weight and model configuration asset digests, and third-party runtime dependencies. An earlier coffee attempt stopped during foreground extraction. The rerun used the locked Vision, Quartz, and CoreML dependencies from the local cache.

### Robot ABBA

The gate requires at least 15% lower mean XNU peak and at most 5% higher mean CLI latency. Each run starts a fresh process. The rerun uses an original-default full warm-up followed by candidate `default → quality → quality → default`. The last run omits the policy flag.

| Session | Mean sampled XNU peak (GiB) | Peak reduction | Mean end to end (s) | Latency change | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Initial | 16.65 → 12.67 | 23.93% | 181.91 → 194.96 | +7.18% | Latency exceeded 5% |
| Controlled rerun | 17.20 → 12.54 | 27.10% | 174.66 → 172.23 | −1.39% | Passed |

Both sessions reproduced the same output bytes within each group. Combining all eight robot runs gives a 2.98% mean latency increase. This is descriptive, and the rerun supplies the controlled gate result. The host was on AC power during the rerun. The Shape stage varied from 62.61 to 102.08 seconds during the rerun and the logs do not attribute that variation to a specific cause.

### Measurement and regression checks

The live process `task_vm_info.phys_footprint` was sampled approximately every 50 ms. The Darwin arm64 layout used offset 144, size 372 bytes, and return count 93. MLX peaks come from the allocator counters scoped to Shape and Paint. Asset hashing follows inference and sampling.

The input images are robot (`assets/example_images/Camera_1040g34o31hmm0kqa42405np612cg9dc6aqccf38.png`), coffee (`productization/inputs/coffee.png` from the December 9 paired benchmark), and aloe (`assets/test_inputs/aloe_plant.png`). Each run used Shape 30 steps, guidance 5, seed 42, octree 256, Paint 15 steps, guidance 3, seed 0, a 40,000-face remesh target, 1024² view rendering, 2048² texture baking, and automatic foreground handling.

The 49 targeted Python checks, three Torch CFG comparisons, seven acceptance-script checks, and standalone discovery of the default-policy regression passed. Strict reference loading matched all 686 weight names and shapes. Public CLI help exposed the opt-in flag.

## Reproduce

Use the [standalone MLX setup](mlx-torch-free-runtime.md). Point `HUNYUAN3D_ARTIFACTS_ROOT` at the existing weights. For sampling, set `PYTHON` to the standalone interpreter, `GUARD` to the shared `run_checked.py`, and `EXPERIMENT` to the local `experiments/apple-mobile-runtime/round2-low-memory` directory in the research worktree. Set `RUNNER` to the frozen `runner/run_quality_cli.py` in the evidence directory and choose a new `OUTPUT` and unique `TAG` for each run. Run from the candidate checkout.

```sh
export PYTHONPATH="$EXPERIMENT"
export PYTHONDONTWRITEBYTECODE=1
rtk proxy "$PYTHON" -u "$GUARD" "$TAG" "$PYTHON" -u "$RUNNER" \
  --checkout-root "$PWD" --image "$IMAGE" --output-dir "$OUTPUT" \
  --execution-policy quality
```

Use the slot names `1-baseline`, `2-quality`, `3-quality`, and `4-baseline` for robot, and the first two slots for coffee and aloe. Copy the guard log and receipt next to each slot using the names `<slot>-try1.log` and `<slot>-try1.run.json`.

```sh
rtk proxy "$PYTHON" "$EXPERIMENT/compare.py" --candidate quality "$CASE" \
  --baseline-dir "$CASE/1-baseline" --candidate-dir "$CASE/2-quality" \
  --output-dir "$COMPARISON"
rtk proxy "$PYTHON" "$EXPERIMENT/summarize_abba.py" --production-cli "$ROBOT"
```

The research worktree preserves the original samples under `experiments/apple-mobile-runtime/round2-low-memory/results/quality-release-9394D5/`. See `robot/production-abba-02.json` for the initial result and `retry-vision-01/post-matrix-02/` for the controlled comparisons, ABBA, and tests. `retry-vision-01/run-matrix.zsh` specifies the run order, and `runner/source.sha256` identifies the measurement scripts.

This run verifies single-process generation on a 48 GiB Mac. Memory capacity requirements on smaller Macs remain **Estimated**. Sustained and batch generation have separate acceptance criteria.
