# Mac memory and generation benchmarks

[Download the 35-cell matrix](macos-capacity.csv) · [Quality measurements and reproduction](macos-quality-validation.md)

The M5 Pro with 48 GiB completed the full Torch MPS and MLX workloads. The default and Quality MLX runs produced matching files on all three inputs. Quality reduced the largest sampled physical footprint in those pairs from 17.61 to 12.73 GiB while using the same model files. The largest Quality sample including repeated jobs was 13.08 GiB.

## Capacity estimates

**Estimated** margins in GiB use nominal capacity minus a 4 GiB planning reserve and the largest sampled XNU footprint in the specified runs. A negative margin means the workload exceeds that budget. A positive margin leaves room under that assumption. Other processes, memory compression, swap, allocator behavior on smaller machines and peaks between samples can change the result.

| Mac GiB | Hardware evidence | Torch MPS | MLX default | MLX Quality | MLX Low Memory | Native Shape / Paint |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Estimated | — | -13.61 | -9.08 | -5.63 | +2.99 / +1.41 |
| 16 | Estimated | — | -5.61 | -1.08 | +2.37 | +10.99 / +9.41 |
| 24 | Estimated | — | +2.39 | +6.92 | +10.37 | +18.99 / +17.41 |
| 32 | Estimated | — | +10.39 | +14.92 | +18.37 | +26.99 / +25.41 |
| 48 | Verified runs | — | +26.39 | +30.92 | +34.37 | +42.99 / +41.41 |
| 64 | Estimated | — | +42.39 | +46.92 | +50.37 | +58.99 / +57.41 |
| 96+ | Estimated | — | +74.39 | +78.92 | +82.37 | +90.99 / +89.41 |

Only the 48 GiB row has measured runs. Its margins are estimates too. The 96+ row uses 96 GiB. Torch has only peak resident set size (RSS) for this comparison, so the table leaves its XNU margin blank. The Native column gives two independent component budgets. The full native pipeline has no measured peak.

At 16 GiB, Low Memory has an estimated +2.37 GiB margin. The default and Quality policies first have positive margins at 24 GiB. All three exceed the 8 GiB budget. Repeated jobs on a 16 GiB Mac still need pressure and swap measurements. Concurrent jobs and higher-resolution settings require separate measurements even at 64 or 96 GiB.

## Measured workload on the 48 GiB Mac

**Verified** ranges cover Robot, Coffee and Aloe on the Python routes. Native results cover Robot and Aloe. The downloadable matrix repeats these 48 GiB reference metrics for comparison across capacities. Timings and throughput apply only to the measured machine.

| Runtime | Sampled XNU or peak RSS (GiB) | MLX peak Shape / Paint (MiB) | Weights (GiB) | Shape (s) | Paint (s) | End to end (s) | Output checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Torch MPS | RSS 16.46–17.95 | N/A | 15.672 | 86.15–94.62 | 188.96–199.62 | 317.88–319.20 | 3 watertight, 1024² PBR |
| MLX default | XNU 16.57–17.61 | 8208.50 / 17435.10 | 16.309 | 61.54–90.26 | 65.84–97.39 | 141.89–202.52 | 3 watertight, pair reference |
| MLX Quality | XNU 12.46–12.73 | 8208.50 / 11427.80 | 16.309 | 61.60–102.08 | 64.72–85.93 | 140.61–202.71 | 3 exact pairs |
| MLX Low Memory | XNU 9.08–9.63 | 8208.50–8290.50 / 8048.50 | 16.309 | 60.16–71.44 | 63.86–81.60 | 137.82–173.07 | 3 exact Quality matches |
| Native components | XNU 1.010 / 2.587 | 913.52–913.54 / 2622.44 | 4.018 / 9.658 | 40.46–45.27 | 95.16–96.49 | unmeasured | Shape 2/2, Paint 1/2 |

- Torch used the December 9 FP16 MPS recipe. Shape reports its internal total, Paint reports inference, and wall time includes loading, remeshing, baking, export and preview. The exporter downsampled both PBR maps to 1024². RSS and MLX allocator counters have different scopes from process physical footprint.
- The paired MLX CLI runs used revision `71db3013`, Python 3.11.16 and MLX 0.32.4 on macOS 27.3.1. Shape ran 30 steps at octree resolution 256. Paint ran 15 steps with six views, 1024² rendering and 2048² baking. Torch used the same stage settings. MLX timings are stage totals and CLI wall time. The CLI sampled XNU approximately every 50 ms. The same inputs, foreground, models and settings produced matching Shape and PBR GLBs, 12 Paint images and four preview views within each pair.
- Weight sizes count the logical bytes of five Torch files and eight MLX files, excluding configuration and optional foreground and super-resolution weights. Quality chunks VAE work and loads a lean FP32 reference network. It retains batched guidance and uses the existing payload.
- On December 30, each Low Memory run started in a fresh process with the same weights and settings as Quality. Staging DINOv2 and Reference UNet reduced peak memory. The 22 files per input matched the first fresh Quality run of the repeated benchmark byte for byte. Paint times exclude deferred weight loading. End-to-end times include it. Robot overlapped an Xcode build. Runs in separate measurement windows do not establish a speedup.
- The December 29 Swift Shape Alpha Debug run used compact expert rows, a q8 blocks-only DiT, 15 steps and grid 32. Each watertight GLB matched the corresponding fixed-row output. Shape time includes validation and export. The separate Release Paint prototype started with fixed UV geometry, foreground and initial noise, streamed both UNets and used sequential guidance. Its 15-step result passed on Aloe (final NRMSE 0.00864). Robot exceeded the 0.01 limit (0.01583) and failed the atlas check. Native XNU entries show maxima at instrumented events. The two payloads contain three Shape and five Paint files, respectively. Shared lifecycle, combined latency and end-to-end quality remain open.

### Native Paint diagnostic build

On December 30, a separate build used a precise VAE with copied buffers and saved its conditioning tensors. The times include that extra write. The capacity table uses the earlier streaming build. These measurements show how the Paint budget changes with the build and instrumentation.

| Input | XNU MiB | MLX peak MiB | Render through export (s) | Final NRMSE | Color / material MAE | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Robot | 2937.67 | 2622.44 | 88.03 | 0.015683 | 0.897 / 1.198 | Over limit |
| Aloe | 2989.61 | 2622.44 | 83.37 | 0.006910 | 0.491 / 0.446 | Passed |

## Repeated requests and batch limits

The earlier Robot pilot completed three serial requests in one process per policy. The baseline sampled 15.75–16.93 GiB, and the chunked prototype sampled 11.94–12.55 GiB. Both repeated their original GLB hashes. The default capacity calculation uses the larger peak from the paired CLI runs.

The later Quality benchmark completed 27/27 requests across three rounds per mode. Throughput was **same 24.31/h / fresh 24.14/h / queue 24.54/h**. Each request reloaded the models. The same-process run reused the interpreter. Fresh mode started a new process per job. FIFO dispatched one new process at a time with three arrivals per round. The budget takes the maximum over the paired Quality runs and these sustained groups. Some measurements overlapped CPU builds. The mode timings describe observed workloads, with no claim of a causal speedup.

Across revisions, the first three same-process outputs matched the archived Quality Shape GLBs, PBR geometry and UVs, decoded foreground, all Paint images, both embedded texture maps and the four-view preview. Encoded file hashes differed for some images and PBR GLBs. The runs used Pillow 13.0.0 and 11.3.0. The cause of the encoding differences remains unverified.

The Low Memory reuse check injected a load failure before the first reference pass. The same Paint instance then completed two Robot requests, matching the archived final latents and all 12 RGB images each time. This exercise covered Paint only. Full-pipeline reuse and parallel batch limits remain unmeasured. Torch and both Swift components lack serial and concurrent batch measurements here.
