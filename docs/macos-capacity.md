# Mac memory and generation benchmarks

[Download the 35-cell matrix](macos-capacity.csv) · [Quality measurements and reproduction](macos-quality-validation.md)

The M5 Pro with 48 GiB completed the full Torch MPS and MLX workloads. The default and Quality MLX runs produced matching files on all three inputs. Quality reduced the largest sampled physical footprint in those pairs from 17.61 to 12.73 GiB while using the same model files. Including repeated jobs, Quality peaked at 13.08 GiB. Low Memory peaked at 8.15 GiB across three fresh processes and 9.83 GiB when interleaved with an experimental policy in two longer sessions. All 66 files from the fresh runs and 132 from the interleaved Low Memory runs matched archived Quality outputs byte for byte.

## Capacity estimates

**Estimated** margins in GiB use nominal capacity minus a 4 GiB planning reserve and the largest sampled XNU footprint in the specified runs. A negative margin means the workload exceeds that budget. A positive margin leaves room under that assumption. Other processes, memory compression, swap, allocator behavior on smaller machines and peaks between samples can change the result.

| Mac GiB | Hardware evidence | Torch MPS | MLX default | MLX Quality | MLX Low Memory | Native Shape / Paint |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Estimated | — | -13.61 | -9.08 | -5.83 | +2.99 / +1.35 |
| 16 | Estimated | — | -5.61 | -1.08 | +2.17 | +10.99 / +9.35 |
| 24 | Estimated | — | +2.39 | +6.92 | +10.17 | +18.99 / +17.35 |
| 32 | Estimated | — | +10.39 | +14.92 | +18.17 | +26.99 / +25.35 |
| 48 | Verified runs | — | +26.39 | +30.92 | +34.17 | +42.99 / +41.35 |
| 64 | Estimated | — | +42.39 | +46.92 | +50.17 | +58.99 / +57.35 |
| 96+ | Estimated | — | +74.39 | +78.92 | +82.17 | +90.99 / +89.35 |

Only the 48 GiB row has measured runs. Its margins are estimates too. The 96+ row uses 96 GiB. Torch has only peak resident set size (RSS) for this comparison, so the table leaves its XNU margin blank. The Native column gives two independent component budgets. The full native pipeline has no measured peak.

At 16 GiB, Low Memory has an estimated +2.17 GiB margin using the largest observed Low Memory request. Using only the fresh processes gives +3.85 GiB. The default and Quality policies first have positive margins at 24 GiB. All three exceed the 8 GiB budget. Repeated jobs on a 16 GiB Mac still need pressure and swap measurements. Concurrent jobs and higher-resolution settings require separate measurements even at 64 or 96 GiB.

## Measured workload on the 48 GiB Mac

**Verified** ranges cover Robot, Coffee and Aloe on the Python routes. Native results cover Robot and Aloe. The downloadable matrix repeats these 48 GiB reference metrics for comparison across capacities. Timings and throughput apply only to the measured machine.

| Runtime | Sampled XNU or peak RSS (GiB) | MLX peak Shape / Paint (MiB) | Weights (GiB) | Shape (s) | Paint (s) | End to end (s) | Output checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Torch MPS | RSS 16.46–17.95 | N/A | 15.672 | 86.15–94.62 | 188.96–199.62 | 317.88–319.20 | 3 watertight, 1024² PBR |
| MLX default | XNU 16.57–17.61 | 8208.50 / 17435.10 | 16.309 | 61.54–90.26 | 65.84–97.39 | 141.89–202.52 | 3 watertight, pair reference |
| MLX Quality | XNU 12.46–12.73 | 8208.50 / 11427.80 | 16.309 | 61.60–102.08 | 64.72–85.93 | 140.61–202.71 | 3 exact pairs |
| MLX Low Memory (fresh) | XNU 8.05–8.15 | 7214.00–7264.00 / 5968.80 | 16.309 | 61.14–66.65 | 64.83–68.39 | 142.30–145.93 | 3 exact Quality matches |
| Native components | XNU 1.010 / 2.647 | 913.52–913.54 / 2526.71 | 4.018 / 9.658 | 40.46–45.27 | 89.07–92.55 | unmeasured | Shape 2/2, Paint 2/2 |

- Torch used the December 9 FP16 MPS recipe. Shape reports its internal total, Paint reports inference, and wall time includes loading, remeshing, baking, export and preview. The exporter downsampled both PBR maps to 1024². RSS and MLX allocator counters have different scopes from process physical footprint.
- The paired MLX CLI runs used revision `71db3013`, Python 3.11.16 and MLX 0.32.4 on macOS 27.3.1. Shape ran 30 steps at octree resolution 256. Paint ran 15 steps with six views, 1024² rendering and 2048² baking. Torch used the same stage settings. MLX reports stage totals and wall time from foreground preparation through export and preview. Process startup, the final audit and report writing fall outside this interval. The CLI sampled XNU approximately every 50 ms. The same inputs, foreground, models and settings produced matching Shape and PBR GLBs, 12 Paint images and four preview views within each pair.
- Weight sizes count the logical bytes of five Torch files and eight MLX files, excluding configuration and optional foreground and super-resolution weights. Quality chunks VAE work and loads a lean FP32 reference network. It retains batched guidance and uses the existing payload.
- Low Memory at `37aef40` (PR #61) used the same settings and weights as Quality. Run the MLX CLI with `--execution-policy low-memory` to load the Shape models in sequence and defer the Paint models until needed. Shape and Paint times exclude deferred loads. Wall time includes them. Each input matched all 22 files from its first fresh Quality run. Separate measurement windows limit timing comparisons. [CLI data and per-input comparisons](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/macOS-MLX-Quality-2026-12-29#low-memory-分阶段加载-shape-模型)
- The December 29 Swift Shape Alpha Debug run used compact expert rows, a q8 blocks-only DiT, 15 steps and grid 32. Each watertight GLB matched the fixed-row output. Shape time includes validation and export. The Shape and Paint payloads contain three and five files respectively.
- Swift Paint at `1bc71a8` (PR #57) used the Release `--paint-engine` command with `--capture-trajectory`. Each run started with a fixed UV mesh, foreground and noise. Times cover process events from `start` to `released`, including snapshots, baking and GLB export. Both final latents matched Python exactly. Both outputs passed the atlas, seam and geometry checks. The Paint budget uses the larger peak from these two runs. [Per-run evidence](https://raw.githubusercontent.com/wiki/AmatsuZero/Hunyuan3D-2.1-macOS/assets/paint-residency-2026-12-30/full.json)

### Earlier Native Paint diagnostics

The earlier streaming prototype peaked at 2.587 GiB and passed on Aloe. Robot exceeded the 0.01 final NRMSE limit and failed the atlas check. The following diagnostic build used a precise VAE with copied buffers and saved its conditioning tensors. The times include that write. These results predate the two passing Paint runs in the capacity table.

| Input | XNU MiB | MLX peak MiB | Render through export (s) | Final NRMSE | Color / material MAE | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Robot | 2937.67 | 2622.44 | 88.03 | 0.015683 | 0.897 / 1.198 | Over limit |
| Aloe | 2989.61 | 2622.44 | 83.37 | 0.006910 | 0.491 / 0.446 | Passed |

## Repeated requests and batch limits

The earlier Robot pilot completed three serial requests in one process per policy. The baseline sampled 15.75–16.93 GiB, and the chunked prototype sampled 11.94–12.55 GiB. Both repeated their original GLB hashes. The default capacity calculation uses the larger peak from the paired CLI runs.

The later Quality benchmark completed 27/27 requests across three rounds per mode. Throughput was **same 24.31/h / fresh 24.14/h / queue 24.54/h**. Each request reloaded the models. The same-process run reused the interpreter. Fresh mode started a new process per job. FIFO dispatched one new process at a time with three arrivals per round. The budget takes the maximum over the paired Quality runs and these sustained groups. Some measurements overlapped CPU builds. The mode timings describe observed workloads, with no claim of a causal speedup.

Across revisions, the first three same-process outputs matched the archived Quality Shape GLBs, PBR geometry and UVs, decoded foreground, all Paint images, both embedded texture maps and the four-view preview. Encoded file hashes differed for some images and PBR GLBs. The runs used Pillow 13.0.0 and 11.3.0. The cause of the encoding differences remains unverified.

Separate Low Memory tests injected a load failure before the first Shape DiT or Paint reference pass. Each instance then completed two Robot requests. Shape reproduced the final latents and GLB. Paint reproduced the final latents and all 12 RGB images. Reusing a loaded pipeline and running concurrent jobs still require separate tests. The Native Paint table covers complete runs from fixed UV geometry. Repeating just the denoiser measures a smaller workload.

### Interleaved Low Memory requests

**Verified** on the 48 GiB M5 Pro. Two processes each ran Robot, Coffee and Aloe in pairs. Each pair ran Low Memory once and a candidate with all three Shape models loaded up front once. The second process reversed each pair. Each request rebuilt the models. The harness used the Low Memory CLI entry point, intercepted the Shape constructor for the candidate and checked the loaded objects in both modes. Paint used staged loading and batched guidance throughout. All 264 files matched the archived outputs across the 12 requests.

| Mode (6 requests each) | Sampled XNU (GiB) | MLX peak Shape / Paint (MiB) | Median Shape / Paint (s) | Median end to end (s) | Calls/h |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low Memory | 8.02–9.83 | 7214.0 / 5968.8 | 80.90 / 80.04 | 174.44 | 21.21 |
| Resident Shape experiment | 9.05–10.76 | 8208.5 / 5968.8 | 82.52 / 84.81 | 183.84 | 20.81 |

Stage times exclude loading. End-to-end time runs from foreground preparation through export and preview. Calls/h divides the six calls by their summed CLI entry-point time in hours, including audit and reporting. It excludes harness cleanup and time spent running the other mode.

The first request in each process started at 0.087 GiB. Later requests started at 1.73–1.98 GiB. After garbage collection and MLX cache clearing, XNU measured 1.73–1.98 GiB, MLX cache was empty and MLX active memory was 32 bytes. The sampler targeted 50 ms. Its largest observed gap was 6.05 s, so brief peaks could be higher. The budget uses the largest Low Memory sample across fresh and mixed sessions.

Resident Shape was faster in 2 of 6 pairs. Of the 3 pairs with matching thermal states at all four endpoints and zero observed system swap-out during either request, 1 favored resident Shape. System-wide swap-out occurred during 2 of the 12 requests. Each input had two observations per mode. The observed timing advantage varied across pairs. The candidate missed the requirement to improve all three inputs in both orders, so it remains experimental. [Pair measurements and per-request data](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/macOS-MLX-Quality-2026-12-29#low-memory-连续生成与-shape-常驻对照)

### Activation lifetime in Low Memory

**Verified** on a 48 GiB M5 Pro at `e63ce49`. Low Memory evaluates each denoising step. We screened four additional evaluation points on Robot. Each candidate needed to preserve the outputs and lower **both** sampled physical footprint and MLX peak by at least 128 MiB to advance to a multi-input trial. All four preserved the outputs. The Paint reference trial showed the largest savings, 81.47 MiB for XNU and 20.82 MiB for MLX.

| Stage and evaluation point | XNU peak (MiB) | MLX peak (MiB) | Stage wall time (s) | Thermal state |
| --- | ---: | ---: | ---: | --- |
| Shape · per step | 8231.65 | 7214.02 | 79.55 | nominal → fair |
| Shape · self-attention | 8261.75 | 7215.54 | 84.42 | fair → fair |
| Shape · DiT block | 8198.41 | 7279.57 | 84.46 | nominal → fair |
| Paint · per step | 7241.00 | 5968.76 | 94.04 | fair → fair |
| Paint · reference block | 7159.53 | 5947.93 | 93.78 | fair → fair |
| Paint · inner block | 7878.94 | 5968.76 | 94.38 | fair → fair |

Each row used a fresh process with the same instrumentation, once per configuration. Each candidate evaluated the named output on every invocation using the existing attention kernels. Sampling targeted 50 ms. Periodic sampling gaps reached 0.18 s in Shape and 1.46 s in Paint, so short peaks may be higher. Thermal snapshots bracket the launch queue and run. Timings include diagnostic overhead such as Paint latent hashing.

- **Shape** started with a fixed RGBA foreground. The timer covered pipeline construction, 30 steps of batched guidance, mesh extraction at resolution 256, GLB export and cleanup. Each run recorded 630 self-attention calls and 630 DiT blocks. All three final latent arrays and watertight GLBs matched the archived Low Memory run byte for byte.
- **Paint** started with the fixed foreground and white mesh. The timer covered remeshing through PBR export and preview. Each run recorded 16 reference blocks and 240 inner blocks. The initial noise and all 15 latent states matched across schedules. Each run reproduced 20 archived files byte for byte, including both texture types and the PBR GLB. Evaluating after every reference block reduced the sampled peak during reference loading and execution from 7196.46 to 6623.55 MiB. All three Paint runs reached their highest sampled footprint during denoising.

These measurements cover the Python MLX stages independently. The [experiment log and per-run data](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/macOS-MLX-Quality-2026-12-29#shape-与-paint-逐块求值) include the input, output and telemetry hashes.

### Routed experts in Low Memory

**Verified** on the 48 GiB M5 Pro with Python MLX 0.32.4. Low Memory now evaluates each routed expert's output before running the next expert. The shared expert keeps its existing schedule. This costs 1,440 additional evaluation points for a 30-step Shape request with six MoE blocks and eight routed experts per block.

| Input | XNU before → after (MiB) | MLX before → after (MiB) | Shape before → after (s) |
| --- | ---: | ---: | ---: |
| Robot | 8262.80 → 7970.82 | 7214.02 → 7026.15 | 80.88 → 92.93 |
| Coffee | 8220.00 → 7923.94 | 7214.02 → 7026.15 | 84.89 → 97.49 |
| Aloe | 8263.66 → 7966.74 | 7214.02 → 7026.15 | 89.80 → 94.25 |

Each pair compared `86b528b` with `a54cb10` in fresh processes using the same RGBA foreground, FP16 weights, batched guidance, seed 42 and 256 grid. The candidate ran first for Robot and Aloe. Timing covered pipeline construction through GLB export and cleanup. All six runs matched the archived final latents and watertight GLBs byte for byte. Each pair saved over 128 MiB on both counters. Elapsed time rose by 5–15% in these single pairs. XNU sampling targeted 50 ms with a maximum observed gap of 0.32 s.

Three fresh Low Memory CLI runs at `a54cb10` also reproduced all 66 archived files byte for byte, including the PBR GLBs and four-view previews. The arrows compare earlier [#61](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/pull/61) measurements with these runs.

| Input | CLI XNU (GiB) | Shape MLX (MiB) | Paint MLX (MiB) | New CLI time (s) | System swap-out (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Robot | 8.055 → 7.600 | 7264.0 → 7076.1 | 5968.8 | 218.93 | 2.61 |
| Coffee | 8.072 → 7.843 | 7214.0 → 7026.1 | 5968.8 | 198.80 | 1.67 |
| Aloe | 8.149 → 7.683 | 7214.0 → 7026.1 | 5968.8 | 193.42 | 0.00 |

The CLI runs used different measurement windows. System swap-out occurred during two new runs. Gaps between XNU samples reached 5.80 s, so short peaks may be higher. The capacity table retains the earlier 9.83 GiB mixed-session peak until repeated requests with this schedule have been measured. [Full data and telemetry summaries](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/macOS-MLX-Quality-2026-12-29#low-memory-逐个求值-shape-路由专家)
