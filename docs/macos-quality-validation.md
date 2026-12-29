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

The measurements above cover individual generations. See the [Mac capacity matrix](macos-capacity.md) for hardware coverage and **Estimated** memory margins.

## Serial generation and batch throughput

**Verified on December 30, 2026.** A 48 GiB M5 Pro completed 27 Quality requests under an exclusive GPU guard with zero failures. The three groups each ran Robot, Coffee and Aloe in that order for three rounds. Every input repeated the same 16 SHA-256 digests across all nine of its runs. These cover the foreground, Shape GLB, PBR GLB, four-view preview and 12 Paint views.

| Mode | Completed | Jobs/h | Mean CLI (s) | Mean service (s) | Mean / max wait (s) | Peak XNU (GiB) | Cleared first / last / max (GiB) | System swap in / out (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| same | 9/9 | 24.31 | 146.74 | 148.11 | 0.00 / 0.00 | 13.08 | 1.84 / 1.81 / 1.96 | 19.58 / 0.00 |
| fresh | 9/9 | 24.14 | 147.51 | 149.10 | 0.00 / 0.00 | 12.94 | 1.79 / 1.80 / 1.86 | 2.48 / 0.00 |
| queue | 9/9 | 24.54 | 145.18 | 146.70 | 146.26 / 299.54 | 12.47 | 1.83 / 1.80 / 1.86 | 4.17 / 0.00 |

The same process cleared to 1.84 GiB after the first request and 1.81 GiB after the ninth. All 27 post-clear samples reported 32 active bytes and zero cached bytes in MLX. The three groups ran in a fixed order. Some runs overlapped CPU builds, so the throughput differences cannot establish which strategy is faster. The FIFO group reached 299.54 seconds of waiting before a request even began.

The original measurements used main at `1625b55` for same and fresh, and `590dd8e` for queue. The Python model code, CLI and lockfile matched across these revisions. This environment used Python 3.11.16, MLX 0.32.4 and Pillow 11.3.0. Compared with the earlier Quality run on Pillow 13.0.0, the first round reproduced the decoded pixels, PBR geometry and UVs and the Shape GLB. Some encoded images and PBR GLBs differed in bytes. The cause remains open.

[Per-request CSV](https://raw.githubusercontent.com/wiki/AmatsuZero/Hunyuan3D-2.1-macOS/assets/macos-quality-sustained-2026-12-30/requests.csv) · [Run settings, group metrics and output hashes](https://raw.githubusercontent.com/wiki/AmatsuZero/Hunyuan3D-2.1-macOS/assets/macos-quality-sustained-2026-12-30/summary.json)

### Reproduce the serial benchmark

Use the same standalone environment and model paths as above. Run from the repository root, with `COFFEE` set to the original image and `OUT` set to an existing directory outside all model trees. Give each command exclusive GPU access and a new output directory.

```sh
"$PYTHON" -I -B -u experiments/apple-mobile-runtime/quality_sustained.py --coffee "$COFFEE" --output-dir "$OUT/same" --mode same
"$PYTHON" -I -B -u experiments/apple-mobile-runtime/quality_sustained.py --coffee "$COFFEE" --output-dir "$OUT/fresh" --mode fresh
"$PYTHON" -I -B -u experiments/apple-mobile-runtime/quality_sustained.py --coffee "$COFFEE" --output-dir "$OUT/queue" --mode queue
```

Use the original coffee PNG with SHA-256 `bc7c679e93a04b35aef5c5d644f0293d6aac8df7ccbba06f1d5bdddc0285050b` for comparable results. An alternative image establishes a new baseline. Each mode runs three rounds of Robot, Coffee and Aloe by default. `--rounds 1` is a smoke run with repeatability left unset.

- Same reuses one interpreter and reconstructs the models per request. Fresh launches one interpreter per request. Queue simulates simultaneous arrivals at the start of each round and dispatches three fresh interpreters in sequence.
- Every request calls the checked-in CLI's main function with the image, output directory and Quality policy. The report contains the stage durations and MLX peaks. The harness records request service time including imports, product validation and cleanup. Throughput counts successful jobs per elapsed group hour, including failed jobs' time.
- The XNU sampler targets a 50 ms interval on Darwin arm64. It captures the process footprint through CLI return and again immediately after garbage collection and clearing the MLX cache. Host swap counters span each measured request and include activity from other processes.
- Inspect each group's summary, per-request outcome, report, logs and the external guard receipt. Check matching input hashes and model identities across groups. Compare the 16 output digests per case across all three modes before claiming cross-mode equality. Within one mode, a failed request, repeated-output drift, identity change or unexpected process count causes a nonzero exit. Raw logs can contain local paths.
- This portable reproduction follows the recorded protocol. The original run used an external evidence harness with additional archived-input, checkout and environment checks. Each local run writes its own summary and per-request samples.
