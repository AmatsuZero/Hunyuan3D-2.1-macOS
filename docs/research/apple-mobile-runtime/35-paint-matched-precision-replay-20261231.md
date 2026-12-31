# Paint weights and cross-platform replay

## Build and inputs

The macOS and iPhone candidates were built from PR #71 head `94e8139`, merged as `e19eedf`. Xcode 27.3 used mlx-swift 0.33.1 and `MTL_FAST_MATH=NO`. Both build logs show safe Metal math with precise FP32 functions. Xcode generated the Metal libraries for each platform. The iPhone used a personal development signature with Increased Memory Limit.

Robot and Aloe use archived meshes, UVs, RGBA foregrounds and initial noise. The q8 profile combines q8 DINO, lean FP16 Reference UNet and q8 Inner UNet. The Mac q8 bundle manifest matched the copy pulled from the iPhone byte for byte. Comparisons to Python Quality use the original dense Python captures. Timings are individual replay measurements with diagnostics enabled.

## macOS M5 Pro

| Sample | Profile | Trajectory | Final latent NRMSE | Albedo / material MAE | Sampled XNU peak MiB | Render to export s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Robot | Dense | 75/75 | 0.00000 | 0.372 / 0.339 | 2,711.3 | 122.5 |
| Aloe | Dense | 75/75 | 0.00000 | 0.244 / 0.179 | 2,558.6 | 145.3 |
| Robot | DINO q8 + Ref FP16 + Inner q8 | 21/75 | 0.05059 | 1.795 / 2.931 | 2,418.9 | 115.5 |
| Aloe | DINO q8 + Ref FP16 + Inner q8 | 49/75 | 0.02217 | 0.865 / 1.164 | 2,342.5 | 119.3 |
| Robot | DINO q8 + Ref FP16 | 35/75 | 0.02602 | 1.124 / 1.495 | 2,216.2 | 138.1 |
| Robot | DINO q8 only | 47/75 | 0.01509 | 0.810 / 1.173 | 2,229.1 | 152.5 |
| Robot | Ref FP16 only | 45/75 | 0.01967 | 1.031 / 1.349 | 2,691.0 | 139.2 |

**Verified.** The dense controls reproduced all 27 condition tensors and the complete 15-step trajectory bit for bit. Both passed the coverage, atlas, seam and embedded-pixel gates. Each tested reduced-precision configuration exceeded at least one numerical and one atlas gate on Robot. Restoring only Inner UNet FP16 reduced final latent NRMSE from 0.05059 to 0.02602, with remaining differences from the q8 DINO and lean FP16 reference combination. These observations support keeping dense Quality as the baseline. The experiment leaves the macOS default runtime untouched.

## Device scope

**Verified on iPhone 16 Pro Max.** The fixed Xcode build completed Robot in **1,084.44 s**, with **1,030.19 s** spent in denoising. Peak XNU footprint was **2,616.81 MiB**, peak MLX was **2,341.55 MiB**, and minimum available process memory was **3,526.58 MiB**. All 45 CFG branches completed, caches released to zero and the device reached serious thermal state. The GLB geometry, UVs, coverage, embedded pixels and seams passed. The albedo and material atlas MAE against Python Quality were **1.801 / 2.388**, so the atlas gate failed.

The matched q8 Mac comparison used the same 15 timesteps, sigmas and initial noise. The first trajectory result outside the numerical gates was `guided_3`. **31/75** metrics passed and the final latent NRMSE was **0.03531**. With dense Python Quality as the oracle, device final latent NRMSE was **0.03978**. Both weight precision and cross-device numerical behavior need coverage before default mobile Paint can pass the existing quality gates.

Aloe was run on the same installed app and profile under run `E6FB9387-1D57-429D-AC0B-9A9BFF491536`. The terminal receipt and complete Documents directory were recovered through a read-only permission-elevated `devicectl` path. The run completed successfully with a sampled XNU peak of **2,642.74 MiB**, minimum available process memory of **3,500.56 MiB**, MLX peak of **2,341.55 MiB**, release footprint of **373.58 MiB**, MLX cache **0 bytes** and thermal state `serious`.

Against the historical Python Quality capture, Aloe matched **9/27** condition tensors and **49/75** trajectory metrics. The final latent NRMSE was **0.02232** with cosine **0.999751**, so strict numerical parity failed. Geometry, UV order, embedded texture presence, coverage structure and GLB export passed. The recovered output is summarized in `ios-aloe-summary-20261231.json`, with raw copy receipts, telemetry, fixture and output files retained under `ios-aloe-run/`. The q8 numerical failure is reproduced independently of the shell sandbox.

The iPhone 17 Pro Max was unavailable and CoreDevice listed no physical iPad. The Mac results establish that the tested q8 profile also has a quality limitation on a 48 GiB Mac.

## Raw evidence

`experiments/apple-mobile-runtime/evidence/paint-engine-matched-q8-20261231.cTSBc9/` contains the device manifest, per-case asset paths, Mac timing logs, 15-step comparison JSON, decoded-view and atlas reports, and `mac-profile-matrix.json`. The Xcode build, resource checks, installation and live rasterizer receipts are in `experiments/apple-mobile-runtime/evidence/paint-rasterizer-package-20261231/`.
