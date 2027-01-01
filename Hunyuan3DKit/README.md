# Hunyuan3DKit

Independent SwiftPM PoC for macOS 14 and iOS 17. The package pins mlx-swift 0.33.1. It exposes the four existing native image operators through C ABI targets and a C++17, pybind11-free smoothing core. The image wrappers compile the existing source directly from this checkout. The public Swift entry points load Safetensors and run one Shape DiT block with skip projection and fixed-capacity MoE, or one Paint block with material attention, reference attention, multiview rotary attention, text and DINO attention. The macOS and iOS AOT rasterizer resources originate from the same MSL file.

```sh
python Hunyuan3DKit/fixtures/parity.py create /tmp/hunyuan-block-parity
cd Hunyuan3DKit
xcodebuild -scheme BlockParity -destination 'platform=macOS' -derivedDataPath /tmp/hunyuan-kit-build build
/tmp/hunyuan-kit-build/Build/Products/Debug/BlockParity \
  /tmp/hunyuan-block-parity/input.safetensors /tmp/hunyuan-block-parity/swift-output.safetensors
cd ..
python Hunyuan3DKit/fixtures/parity.py compare /tmp/hunyuan-block-parity
```

Fixture creation extracts actual checkpoint tensors and generates deterministic short inputs. The Paint fixture exercises two views and two PBR streams with RoPE. The Python oracle used CPU and mlx-swift ran on the default Metal device. **Verified** on M5 Pro for these fixtures, with NRMSE 0.001816 for Shape and 0.000612 for Paint against the preselected 0.01 gate. The raw comparison (`fixtures/parity.json` in the research worktree) and Metal load log (`fixtures/swift-parity.log` in the research worktree) include the tensor metrics and the loaded kernel names. Four texture operators and the mesh smoothing core compiled for arm64 iOS 17. Metal load on the host is independent of device execution and rasterizer output agreement.

The initial macOS build (`swift-macos-build-final.log` in the research worktree) and generic iOS build (`swift-ios-build.log` in the research worktree) used a local checkout of the exact 0.33.1 tag and its pinned submodules. The final macOS build (`swift-macos-pinned-build.log` in the research worktree) and generic iOS Increased build (`../experiments/apple-mobile-runtime/memory-probe/evidence/increased-final-unsigned-build.log` in the research worktree) resolved the remote dependency declared in the worktree manifests. The macOS rerun (`fixtures/pinned-parity.json` in the research worktree) produced identical bytes for each output tensor. Safetensors stored the tensors in a different order, yielding a different file hash. The native geometry fixture (`fixtures/native-geometry-parity.json` in the research worktree) verifies RGB and mask parity against the existing pybind11 implementation for a 40,000-face mesh.

The signed iOS MemoryProbe linked this package and the remote 0.33.1 dependency from the package manifest. Its shared block fixture loaded the same checkpoint tensors and matched Python with Shape and Paint NRMSE 0.001801 and 0.000614. The result and build receipt are in the device evidence (`../experiments/apple-mobile-runtime/memory-probe/evidence/device-block-parity-01/` in the research worktree).

The [rasterizer fixture](fixtures/RasterizerFixture.swift) is shared by the macOS CLI below and the iPhone MemoryProbe. Both produced six covered pixels and zero barycentric error on the same overlapping equal-depth triangle fixture. See the macOS receipt (`fixtures/rasterizer-macos.json` in the research worktree) and iPhone receipt (`../experiments/apple-mobile-runtime/memory-probe/evidence/device-rasterizer-fixture-01/rasterizer-fixture.jsonl` in the research worktree).

Build from the full Git checkout with Xcode and its Metal Toolchain component. The package ships a regular source file identical to the Python renderer's `rasterizer.metal`, so the app bundle is self-contained. Update both copies when changing the shared shader. The [delivery preflight](../experiments/apple-mobile-runtime/preflight/check_hunyuan3dkit_delivery.py) checks their byte equality. Xcode compiles the shader for the selected SDK and embeds `default.metallib` in the Hunyuan3DKit resource bundle. MemoryProbe uses that same package resource. Install the component with `xcodebuild -downloadComponent MetalToolchain` if `xcrun --find metal` fails.

After building `BlockParity` as shown above, run the standalone fixture from the repository root against the generated macOS library.

```sh
xcrun swiftc Hunyuan3DKit/fixtures/RasterizerFixture.swift \
  Hunyuan3DKit/fixtures/run_rasterizer_fixture.swift -o /tmp/hunyuan-rasterizer-fixture
/tmp/hunyuan-rasterizer-fixture \
  /tmp/hunyuan-kit-build/Build/Products/Debug/Hunyuan3DKit_Hunyuan3DKit.bundle/Contents/Resources/default.metallib
```

To inspect the compiler output independently of Xcode's build, compile both platform libraries into a temporary directory.

```sh
out=$(mktemp -d)
src=hy3dpaint/custom_rasterizer/custom_rasterizer/rasterizer.metal
xcrun --sdk iphoneos metal -target air64-apple-ios17.0 -c "$src" -o "$out/rasterizer-ios.air"
xcrun --sdk iphoneos metallib "$out/rasterizer-ios.air" -o "$out/rasterizer-ios.metallib"
xcrun --sdk macosx metal -target air64-apple-macos14.0 -c "$src" -o "$out/rasterizer-macos.air"
xcrun --sdk macosx metallib "$out/rasterizer-macos.air" -o "$out/rasterizer-macos.metallib"
shasum -a 256 "$src" "$out"/*.metallib
```

The historical fixtures used precalculated iOS and macOS libraries with SHA-256 `333baa42e8d5cf0fc4808b5ad4835a1d7217f680a2235980e3a31288a8efd036` and `f1f6f817035648ed99412f842a7fbfccae042c21111d5aff0b4c4895f2c8d489`, respectively.

## Validate an offline Shape bundle

The [Bundle v2 tools](../experiments/apple-mobile-runtime/model-bundle-v2/README.md) pack the three Shape checkpoints into a fresh directory. The Swift validator opens the manifest and payloads read-only, streams the payload digests, and checks the complete name, dtype and dimension set of each of the three architectures implemented by Alpha. Reordering or repacking the same tensor layout is supported. A different layout is rejected before model evaluation, even if its payload digest matches the manifest.

```sh
"$BLOCK_PARITY" --shape-bundle-validate "$BUNDLE_V2"
"$BLOCK_PARITY" --shape-alpha-self-test "$FRESH_FIXTURE_DIR"
```

This validation is accessible on macOS before provisioning a device. The existing Shape generation fixture below continues to accept individual weight files.

## Shape Only Alpha

The Alpha entry point reads a presegmented RGBA PNG and a local Model Bundle v2. The fixed configuration uses 15 steps, a 32-cell grid and seed 42. It creates a new run directory and publishes an untextured `shape.glb` after geometry validation. On iOS, the MemoryProbe adapter handles foreground admission, cancellation, resource checks and telemetry. Both hosts use `ShapeFixture.runAlpha`.

Build `BlockParity` from `Hunyuan3DKit/` using the macOS destination shown above. From the checkout root, set `PYTHON` to the MLX runtime interpreter, `BUNDLE_V2` to the validated three-component bundle, and `FOREGROUND` to a presegmented RGBA PNG. Choose fresh paths for `INPUT` and `OUTPUT`.

```sh
"$PYTHON" Hunyuan3DKit/fixtures/shape_packed.py alpha-input "$INPUT" \
  --bundle "$BUNDLE_V2" --foreground "$FOREGROUND"
mkdir "$OUTPUT"
"$BLOCK_PARITY" --shape-alpha "$INPUT" "$OUTPUT"
"$PYTHON" Hunyuan3DKit/fixtures/shape_port.py check-glb "$OUTPUT"/*/shape.glb
```

For numerical parity, use the same prepared input and the explicit latent in `input.safetensors`. Pass the native MLX image library as `NATIVE_LIBRARY`. Serialize Metal workloads when running this sequence.

```sh
"$BLOCK_PARITY" --shape-alpha-parity "$INPUT" "$INPUT/swift-output.safetensors"
"$PYTHON" Hunyuan3DKit/fixtures/shape_packed.py alpha-compare "$INPUT"
"$BLOCK_PARITY" --shape-surface-parity "$INPUT/swift-output.safetensors" "$OUTPUT/swift-shape.glb"
"$PYTHON" Hunyuan3DKit/fixtures/shape_port.py review-glb \
  "$INPUT/python-shape.glb" "$OUTPUT/swift-shape.glb" "$OUTPUT/full.png" \
  --native-library "$NATIVE_LIBRARY" \
  --reference-label "Python MLX q8"
"$PYTHON" Hunyuan3DKit/fixtures/shape_port.py review-glb \
  "$INPUT/python-fixed-volume.glb" "$OUTPUT/swift-shape.glb" "$OUTPUT/fixed-volume.png" \
  --native-library "$NATIVE_LIBRARY" \
  --reference-label "Python Lewiner / same occupancy"
```

The three numerical gates use identical inputs for the conditioner, first conditioned prediction and VAE occupancy. The full comparison runs both denoisers independently from the same initial latent. The fixed-volume comparison uses the Swift occupancy for both extractors. See [MemoryProbe](../experiments/apple-mobile-runtime/memory-probe/README.md#shape-only-alpha) for device collection and the three-run acceptance command.

**Verified on M5 Pro.** The real 4,314,482,756-byte Shape payload passed Python and Swift verification. The iOS Baseline build targets iOS 17.0 and resolves the same mlx-swift 0.33.1 as the macOS build. The final source snapshot passed 14 synthetic bundle cases and 24 generation/stop cases on the Mac. The collector and three-run validator passed 7 and 23 synthetic cases.

| Fixed-latent case | DINO NRMSE | First prediction NRMSE | VAE NRMSE, matched latent | Final latent NRMSE | Full silhouette IoU | Fixed-volume IoU |
|---|---:|---:|---:|---:|---:|---:|
| robot | 0.002363 | 0.000599 | 0.000292 | 0.2687 | 0.941–0.964 | 0.948–0.982 |
| aloe | 0.002267 | 0.000584 | 0.000269 | 0.2226 | 0.873–0.909 | 0.918–0.951 |

With the normal seed API, robot and aloe produced watertight GLBs with 20,596 and 13,404 triangles. Including bundle validation and export, the macOS runs took 43.56 s and 43.80 s. The stage-sampled XNU peaks were 1,313.41 MiB and 1,313.33 MiB. The output files matched the pre-fix GLBs byte for byte after the streaming digest change.

Both fixed-latent comparisons changed mesh topology, including when both extractors used the same occupancy grid. The raw Mac results and commands are in `experiments/apple-mobile-runtime/model-bundle-v2/alpha-acceptance-RmDCps/` in the research worktree. See `parity-02/` for tensor and geometry metrics, `review-04/` for the contact sheets, `smoke-02/` for normal-seed telemetry, and `final-offline-01/` for fixture and build metadata checks.

To reproduce the device seed reference, prepare a fresh input as above and generate the latent on the Python MLX GPU before running `--shape-alpha-parity` and `alpha-compare`. The default input command uses a NumPy-generated latent for its fixed numerical fixture.

```sh
"$PYTHON" - "$INPUT/input.safetensors" <<'PY'
import sys
import mlx.core as mx

mx.set_default_device(mx.gpu)
mx.random.seed(42)
latent = mx.random.normal((1, 4096, 64), dtype=mx.float16)
mx.eval(latent)
mx.save_safetensors(sys.argv[1], {"latent": latent})
PY
```

### Experimental q4 Shape reload

The public Swift entry points and the standard Alpha commands select q8. To measure q4 on macOS,
include `--component shape-dit-q4-blocks-only` alongside the three Shape components when building a
fresh v2 bundle. Only the selected DiT payload, conditioner and VAE are used in each run. Prepare a
fresh `INPUT` with `alpha-input` as above and point `Q4_OUTPUT` to a new directory.

```sh
"$BLOCK_PARITY" --shape-bundle-validate-q4 "$BUNDLE_V2"
mkdir "$Q4_OUTPUT"
"$BLOCK_PARITY" --shape-alpha-q4 "$INPUT" "$Q4_OUTPUT"
"$PYTHON" Hunyuan3DKit/fixtures/shape_port.py check-glb "$Q4_OUTPUT"/*/shape.glb
"$BLOCK_PARITY" --shape-alpha-parity-q4 "$INPUT" "$INPUT/swift-output.safetensors"
"$PYTHON" Hunyuan3DKit/fixtures/shape_packed.py alpha-compare "$INPUT" --bits 4
```

The parity commands read the explicit latent in `input.safetensors`. Use the same tensor in both
precision runs. The generation commands draw their own starting noise from the Swift seed. For an
isolated MoE test, use `shape_packed.py block` with `--bits 4`, then `--packed-block-q4` and the
usual `compare` command. Both packed formats use affine groups of 64 and keep the MoE gate, input,
time and output projections in FP16.

**Verified on M5 Pro with 15 steps and a 32-cell grid.** Python and Swift passed all three
same-precision stage checks for Robot and Aloe. The terminal denoised latent and final geometry
are measured separately. Replacing q8 with q4 saved 1,507,852,962 bytes of DiT storage, but Robot
lost 28% of its volume and Aloe's minimum silhouette IoU fell to 0.704 against q8. Both q4 meshes
were watertight. Keep q4 experimental. [Measurements and four-view comparisons](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/Bundle-v2-Quantization)

### iPhone 16 Pro Max acceptance

#### Compact MoE Alpha

The default Alpha entry points on macOS and iOS execute each MoE expert on its assigned rows while keeping the existing routing, capacity and sequential CFG rules. The attested source is `bc8d78e610f67c315512be7ec8ad5d183eb811ca`. The personal Baseline app targets iOS 17.0 and uses SDK 27.3 without the increased-memory-limit entitlement.

**Verified on M5 Pro.** The fixed-input DINO, first q8 prediction and matched-latent VAE NRMSEs are 0.002363, 0.000602 and 0.000292 for robot and 0.002267, 0.000605 and 0.000263 for aloe. All eight tensors for each run match the archived Swift results byte for byte. The normal-seed GLBs match the compact MoE benchmark files and pass the geometry checks. The benchmark measured 47.64 → 38.79 s for robot and 56.86 → 43.69 s for aloe, with about 280 MiB lower sampled physical peaks. Each sample ran once per policy.

**Verified on iPhone 16 Pro Max.** The final app passed the offline q8 MoE block comparison at NRMSE 0.001739 against the Python MLX fixture (limit 0.01). All 115 staged weight tensors match the corresponding block 15 payload in the local Bundle v2 reference. The compact Swift block differs from the fixed-row Swift block by NRMSE 0.000172. The earlier launch-flag experiment finished three robot passes in 597.59, 678.33 and 699.42 s with a maximum sampled XNU footprint of 685.75 MiB. The experimental robot GLBs match the reviewed mesh. [Experimental runs and macOS comparison](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/iPhone-Shape-Only-Alpha-2026-12-29)

The final signed executable (`ba0e31c32713b319d18138363536036f11682ed7d44de16b029eb47c2b7ba784`) passed all three offline robot runs with one foreground PID. They used the 15-step, 32-cell, seed-42 profile. The second and third runs started 9.42 and 2.27 s after the preceding release.

| Run | Thermal state at start | Core (s) | Total (s) | Sampled XNU peak (MiB) | XNU after release (MiB) |
|---|---|---:|---:|---:|---:|
| `993A2E92-5926-4ACA-B572-27EB21B2179D` | nominal | 609.80 | 612.83 | 687.56 | 178.10 |
| `D54662F8-1DB6-4FEC-A370-957775B7D795` | serious | 611.01 | 613.74 | 694.44 | 176.00 |
| `B8C73B78-0C72-4396-9085-CFBE61D0379D` | serious | 606.94 | 609.77 | 666.31 | 170.77 |

Every run completed the 630 DiT blocks and 35,937 occupancy queries, cleared the MLX cache and stayed under the 900 s and 1,536 MiB limits with no critical thermal sample. The three GLBs have identical bytes to the reviewed robot mesh. Cancellation, foreground loss, missing VAE data and corrupt VAE data produced the expected terminal receipts, with one cache release and no new GLB per case. See the [device run IDs and local evidence](../experiments/apple-mobile-runtime/memory-probe/README.md#moe-压缩候选的真机回执).

The same signed app generated `aloe` offline in 585.21 s core and 588.25 s total, with a sampled XNU peak of 684.99 MiB. Its watertight GLB matched the reviewed mesh byte for byte, including the outer leaf and the main gaps between leaves. The original network, input, settings and model manifest were restored, and 15 earlier GLBs passed hash readback. This acceptance covers internal Shape Only on the tested iPhone and presegmented RGBA inputs. [Final device report and geometry views](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/iPhone-Shape-Only-Alpha-2026-12-29)

#### Earlier face-contour candidate

The 32-cell candidate uses shared-face contours for surface extraction. It retains 15 steps, a 32-cell grid and seed 42. The signed executable has SHA-256 `9706a8c78118f610b6ad2aed1eb3de9c77ee82d9f474439e66998a921b70bd6c`. The preflight builds cover the attested source snapshot on `main@761830d`, including the bundle layout checks and failed-receipt rollback.

**Verified on December 29, 2026.** Run `51E1ECC8-2E74-4AB4-94F5-BFFA0C4EAF58` generated the 32-cell aloe GLB on an iPhone 16 Pro Max running iOS 27.3.1 with a personal Baseline development signature. Core time was 830.70 s, total time was 833.76 s and the stage-sampled XNU peak was 772.46 MiB. The MLX cache cleared at release and no sample was `critical`. The GLB is watertight, consistently wound and has positive volume. The outward thin leaf has visible continuity and the main gaps between leaves remain visible. Against the same-seed Python MLX q8 reference, four-view silhouette IoU is 0.947–0.967 and symmetric mean Chamfer distance is 0.01005. Euler characteristic is 8 versus 4 and face-connected components are 9 versus 10. Some isolated tips and sharp facets remain.

**Verified robot geometry.** Run `DD829EA1-9568-486F-A07B-EE732808A23C` preserves the eye relief, head projection, arm attachment and main opening. The GLB passes winding, volume and watertightness checks. Against the matching Python MLX q8 reference, four-view silhouette IoU is 0.976–0.980 and symmetric mean Chamfer distance is 0.01198. Euler characteristic is 2 versus 6 and face-connected components are 7 versus 6. Thin edges and small details remain sensitive to the 32-cell sampling grid.

**Verified offline on the 32-cell candidate.** Run `86B868EB-2517-47B3-A703-38D1BB59D19A` generated the reviewed aloe GLB byte for byte with Airplane Mode on and Wi-Fi and cellular data off. Core time was 894.59 s, total time was 897.63 s and the stage-sampled XNU peak was 773.56 MiB. The run started at nominal thermal state, completed all 630 DiT blocks and 35,937 occupancy queries, and released the MLX cache to zero bytes. Readback confirmed restoration of the original network settings, robot input and bundle manifest, and verified the hashes of seven earlier GLBs.

**Verified stop and failure paths.** On the same binary, four independent runs tested cancellation, leaving the foreground, a missing VAE payload and a corrupted VAE payload. Each recorded its expected terminal reason and released the MLX cache to zero bytes. None published a GLB. See the [device run IDs](../experiments/apple-mobile-runtime/memory-probe/README.md#shape-only-alpha).

**Historical latency failure.** The face-contour candidate completed two consecutive offline robot runs in the same foreground process. The second started 6.00 s after the first release. Both GLBs matched the reviewed robot mesh byte for byte and passed the standalone geometry checks.

| Robot run | Thermal state at start | Core (s) | Total (s) | Sampled XNU peak (MiB) | XNU after release (MiB) |
|---|---|---:|---:|---:|---:|
| `B52BA724-7070-4389-8BB6-0E3560E49D4D` | nominal | 881.33 | 884.37 | 775.91 | 178.58 |
| `A8DB5FBD-8D2C-4C1B-8BE2-579F7FA4F8AF` | serious | 963.65 | 966.48 | 769.67 | 171.91 |

Each run completed 630 DiT blocks and 35,937 occupancy queries and released the MLX cache to zero bytes. No `critical` sample was recorded. The warm run exceeded the 900 s core limit by 63.65 s, so the series ended before round three. The DiT stage accounted for 82.05 s of the observed 82.33 s increase between runs. Surface extraction took about 0.025 s in both. The effect of thermal state, block-weight loading and GPU execution still needs separate measurement. See `aloe-32-extractor-crosscheck-01/device-robots-03-resumed/latency-gate-analysis.json` in the local research evidence.

#### Tetrahedral baseline and extractor diagnosis

**Verified on December 29, 2026.** The same iPhone ran tetrahedral candidate `8e8283c` using a personal Baseline development signature. The 4,314,482,756-byte local Shape bundle served all three robot runs in one foreground process. They each completed 630 DiT blocks and 35,937 occupancy queries. Release-to-start gaps for the warm runs were 4.65 and 2.82 seconds.

| Robot run | Starts at | Core (s) | Total (s) | Sampled XNU peak (MiB) | XNU after release (MiB) |
|---|---|---:|---:|---:|---:|
| 1 | nominal | 788.62 | 791.64 | 777.55 | 182.58 |
| 2 | serious | 839.80 | 842.63 | 772.14 | 172.53 |
| 3 | serious | 863.76 | 866.58 | 774.67 | 174.61 |

Each run passed the 900-second and 1,536 MiB gates. The minimum sampled core headroom across the three runs was 2,598.45 MiB. Each run's MLX allocator peak was 1,169.03 MiB, and the MLX cache returned to 0 bytes after each run. XNU footprint is sampled at stage, block and query boundaries.

All three robot GLBs were byte-identical and passed vertex, winding, volume and watertight checks. Against the same-seed Python MLX q8 reference, four-view silhouette IoU was 0.939–0.961 and symmetric mean Chamfer distance was 0.01356 in original GLB coordinates. The four-view sheet and neutral-lit close-up retain the eye relief, attachments and main openings. The polygonal rim is less distinct, and the Euler characteristic changes from 6 to −6. The true q8 MoE single-block fixture matched its Python reference with NRMSE 0.001739 (threshold 0.01).

User cancellation and leaving the foreground stopped at a DiT boundary. Missing and corrupted VAE payloads failed during validation. Each test recorded its terminal reason and one release, with a cleared MLX cache. Fresh device reads verified that all three older GLBs retained their hashes and that the original manifest was restored.

**Verified offline execution.** Aloe finished with Airplane Mode on and Wi-Fi and cellular data off. Core time was 875.15 s, total time was 878.22 s and the sampled XNU peak was 772.03 MiB. The mesh was watertight with positive volume and consistent winding. Compared with Python MLX q8, four-view silhouette IoU was 0.905–0.923 and symmetric mean Chamfer distance was 0.01194. Euler characteristic changed from 4 to −12 and face-connected components from 10 to 5.

In the tetrahedral baseline, the main gaps between leaves remain visible and the outward thin leaf has a local break in the neutral-light close-up. See the [device collection and provenance](../experiments/apple-mobile-runtime/memory-probe/README.md#shape-only-alpha).

**Verified as a separate experiment.** With the 48-cell launch profile, the iPhone completed aloe in 834.84 s core and 837.90 s total. Sampled XNU peak was 774.22 MiB with 2,601.78 MiB minimum sampled headroom. Heat moved from nominal to serious across 759 samples, with zero critical samples and zero MLX cache bytes at release. The run evaluated 117,649 queries. The same-grid Python MLX q8 comparison gave silhouette IoU 0.941–0.961 and Chamfer 0.01078. The left outward leaf is more continuous in the close-ups. The edge remains serrated, and Euler characteristic and components change from 2 to −36 and 4 to 2. Readback confirmed the default 32-cell launch, original robot foreground, original bundle manifest and the four earlier GLBs.

**Verified on macOS from saved 32-cell occupancy.** On the identical Swift occupancy, changing the extractor from Lewiner to tetrahedra moved silhouette IoU to 0.912–0.932 and components from 10 to 6. With Lewiner fixed and only the field changed from Python to Swift, IoU was 0.973–0.978. The Swift face-contour implementation preserved the prominent outward leaf and main gaps with the same Swift field. Its IoU against the Python reference was 0.970–0.977 for aloe and 0.981–0.984 for robot. It passed the shared mesh validator on both saved fields for each sample and a synthetic sphere. The masked-periodic synthetic field changed Euler characteristic from −260 with Lewiner to −254 with face contours. Interior ambiguity remains an open question for production extraction.

Local research evidence lives under `experiments/apple-mobile-runtime/memory-probe/evidence/shape-alpha-device-2_1lxlr0/`. See `aloe-grid48/` for the signed 48-cell experiment, its patch, resource summary, receipt and close-ups. See `aloe-32-extractor-crosscheck-01/` for the occupancy replays, signed candidate, source attestation and 32-cell retest.

## Earlier Shape Only PoC

`ShapeOnly.generate` accepts a segmented foreground image and reads local DINOv2-Large, Shape DiT q8 and Shape VAE files. It uses the native resize kernels, sequential CFG and per-block SafeTensors evaluation. The DINOv2-Large conditioner belongs to Shape. Paint uses the separate DINOv2-Giant checkpoint. The fixture uses a dense 32-cell grid by default and caches the VAE keys and values. The earlier PoC measurements below used marching tetrahedra. The current fixture uses shared-face contours. Its geometry checks cover a finite GLB, watertightness, winding and positive volume. The macOS production Shape pipeline uses hierarchical sampling and Lewiner Marching Cubes.

To create an isolated run directory from the repository root, use a fresh path and the immutable Bundle v2 output. `FOREGROUND` should point to the RGBA foreground from the macOS run. Use `xcodebuild` from `Hunyuan3DKit/` as in the build receipt.

```sh
"$PYTHON" Hunyuan3DKit/fixtures/shape_port.py prepare "$RUN" \
  --bundle "$BUNDLE_V2" --foreground "$FOREGROUND" --steps 15 --resolution 32
"$BLOCK_PARITY" --shape-generate "$RUN" "$RUN/shape.glb"
"$PYTHON" Hunyuan3DKit/fixtures/shape_port.py check-glb "$RUN/shape.glb"
```

`shape_packed.py` creates a single-block or full first-prediction oracle from the Bundle v2 payload, with SHA-256 and affine grouping verified before making the fixture. Use `BlockParity --packed-block` or `--packed-prediction` and then `shape_packed.py compare`. The existing unquantized Paint and Shape fixture retains its original CLI. Raw build, parity, device and geometry evidence is in shape-only-01 (`fixtures/evidence/shape-only-01/` in the research worktree).

**Verified on M5 Pro.** The full 21-block q8 prediction at timestep zero matched Python MLX at NRMSE 0.000593. The DINOv2-Large conditioner matched at 0.002363 with identical pixel tensors and 0.005793 starting from the same RGBA foreground. The Shape VAE matched at 0.001129 for the decoded latent and 0.000217 for occupancy logits across 729 fixed queries. All query signs agreed. To reproduce VAE parity, prepare a run with `shape_port.py prepare --latents`, run `BlockParity --shape-vae-parity "$RUN" "$RUN/swift-vae.safetensors"`, then run `shape_port.py compare-vae "$RUN"`. See the raw parity receipts (`fixtures/evidence/shape-only-01/` in the research worktree).

**Verified on iPhone 16 Pro Max.** Baseline generated the robot GLB (`fixtures/evidence/shape-only-01/shape.glb` in the research worktree) from a segmented RGBA input using three local checkpoints. The 15-step run took 820.54 seconds. The stage-sampled XNU peak was 740.08 MiB and the MLX allocator peak was 1,169.03 MiB. The mesh contained 20,360 triangles and passed watertightness, winding and positive-volume checks. Comparison with the separate 30-step macOS Python pipeline shows visible detail loss and four-view silhouette IoU of 0.854–0.903. See the device summary (`fixtures/evidence/shape-only-01/device-shape-summary.json` in the research worktree), geometry report (`fixtures/evidence/shape-only-01/device-shape-geometry.json` in the research worktree) and contact sheet (`fixtures/evidence/shape-only-01/device-shape-four-views.png` in the research worktree).

## Paint denoising parity

This optional fixture runs the FP16 Inner UNet, three-way CFG and UniPC for 15 steps.
It starts at the six-view conditioning boundary. Use the Python MLX Quality environment
and the local Paint assets. Supply 512×512 RGB PNG files named `reference.png`,
`normal_0.png` … `normal_5.png` and `position_0.png` … `position_5.png` in one directory.
The camera (elevation, azimuth) pairs are (0, 0), (0, 90), (0, 180), (0, 270),
(90, 0) and (−90, 180). Choose a fresh capture path outside the inputs and model tree.

From the checkout root, set `IMAGES` to that directory and run the following commands.
The precise Metal setting applies to this isolated build. Python records the first
model input, text, DINO, 16 reference caches, four RoPE pairs and the full trajectory.
It verifies the replayed final latent against the live pipeline before saving.

```sh
export HUNYUAN3D_ARTIFACTS_ROOT="${HUNYUAN3D_ARTIFACTS_ROOT:-$PWD/artifacts}"
BUNDLES="${HUNYUAN3D_MLX_BUNDLES:-$HUNYUAN3D_ARTIFACTS_ROOT/mlx-bundles}/paint"
CONFIG="$HUNYUAN3D_ARTIFACTS_ROOT/Hunyuan3D-2.1-modelscope/hunyuan3d-paintpbr-v2-1/scheduler/scheduler_config.json"
RUN="$(mktemp -d)"
python Hunyuan3DKit/fixtures/capture_paint_denoise.py "$IMAGES" "$RUN/inputs"
(cd Hunyuan3DKit && xcodebuild -scheme BlockParity -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath "$RUN/build" MTL_FAST_MATH=NO build)
CLI="$RUN/build/Build/Products/Release/BlockParity"
ORACLE="$RUN/inputs/python-output.safetensors"
"$CLI" --paint-scheduler "$ORACLE" "$CONFIG" "$RUN/scheduler.safetensors"
python Hunyuan3DKit/fixtures/paint_denoise.py "$ORACLE" "$RUN/scheduler.safetensors" --scheduler
"$CLI" --paint-denoise "$RUN/inputs/conditions.safetensors" \
  "$BUNDLES/paint-inner-unet-fp16.safetensors" "$CONFIG" "$RUN/denoised.safetensors" \
  --batched-stream-inner-weights > "$RUN/telemetry.jsonl"
python Hunyuan3DKit/fixtures/paint_denoise.py "$ORACLE" "$RUN/denoised.safetensors"
```

Each replay needs a fresh output file. Select one execution mode per run.

| CFG | Resident | Resident with per-block evaluation | Streamed with per-block evaluation |
|---|---|---|---|
| Batched | omit the option | `--bounded-eval` | `--batched-stream-inner-weights` |
| Sequential | `--sequential-cfg` | `--sequential-cfg-bounded` | `--stream-inner-weights` |

`--paint-denoise` feeds the Swift latent back into each subsequent prediction.
For diagnosis, use `--paint-denoise-frozen` and insert `"$ORACLE"` immediately after
the output path, before the mode. This injects Python latents from step two onward
while retaining the Swift solver history. The scheduler-only command consumes the
Python noise predictions. The comparator checks the exact timestep and sigma arrays,
then requires NRMSE ≤ 0.01 and cosine ≥ 0.9999 for every branch, guided prediction
and latent (75 checks, or 30 for scheduler-only). A failed comparison exits nonzero.

To isolate one prediction, add a final zero-based step selector, for example
`--stream-inner-weights --step=14`. For indices 1–14, this reads the previous
Float16 latent from the oracle and combines it with the original model input's
geometry channels; index 0 uses the original model input directly. The output
contains only `model_input`, a one-element `timestep`, `noise_<index>` and
`guided_<index>`. No solver step or solver history is applied. Use a fresh
`.safetensors` path and leave `HY3D_PAINT_DIAGNOSTIC_DIR` unset for this mode.

To replay only the saved dense timestep and convolution operands, use
`BlockParity --paint-operators-frozen TIMESTEP_OPERANDS CONV2_OPERANDS WEIGHTS OUTPUT`.
Pass the `paint-inner-unet-noise` timestep capture and `paint-conv2-frozen-input`
capture from [research #77](../docs/research/apple-mobile-runtime/77-paint-frozen-operator-parity-20270101.md),
the original dense weights, and a fresh `.safetensors` path. The command requires
an MLX GPU and writes only the isolated timestep projections and `conv2` outputs.
This is an operator diagnostic, not the 75-check trajectory comparator.

To check sequential streaming against the same capture, run

```sh
"$CLI" --paint-denoise "$RUN/inputs/conditions.safetensors" \
  "$BUNDLES/paint-inner-unet-fp16.safetensors" "$CONFIG" "$RUN/sequential.safetensors" \
  --stream-inner-weights > "$RUN/sequential.jsonl"
python Hunyuan3DKit/fixtures/paint_denoise.py "$ORACLE" "$RUN/sequential.safetensors"
```

For a stage reuse experiment, replace `--stream-inner-weights` with
`--reuse-inner-stages` and choose a fresh output path. The latter streams one
stage across three independent CFG branches before advancing to the next stage.
Each branch keeps its own skip tensors until the corresponding up block.
This trades a larger live activation set for fewer weight loads. The standalone
Paint Engine continues to use the branch-by-branch schedule.

At each denoising step's start and end, the replay emits cumulative
`inner_weight_loads` (one time embedding per network traversal),
`inner_stage_accesses` and `inner_logical_bytes` for streamed weights.
Subtract the counters at `step_0_start` from `step_14_end` for a full run.
On macOS, `thermal_state` and the optional `process_disk_read_bytes` track
thermal state and process-wide disk reads. Cached pages can yield zero reads.
The counter includes other files and prefetches. Treat missing or decreasing
values as unavailable.

To test partial residency with one branch live at a time, use
`--retain-inner-mib=662` in place of `--stream-inner-weights`. This replay
retains only `up_block_1`, the largest FP16 stage (693,647,360 bytes), from
first use until the replay returns or throws. The budget applies to retained
weight tensors. Allow additional memory for streamed stages, activations and
allocator caches. A budget of 661 MiB or less streams every stage with this
checkpoint. The immutable SafeTensors file is still opened on each branch.

The replay records `inner_cache_limit_bytes`, `inner_retained_bytes`,
`inner_cache_hits` and `inner_cache_hit_bytes`. Subtract hit bytes from
logical bytes to count the tensor payload served by fresh stage dictionaries.
Compare the final `released` event to check MLX memory after cache cleanup.

For an adaptive replay, use `--adaptive-inner-weights`. It permits up to
662 MiB of retained weights when Metal's reported working-set headroom covers
the measured stage size plus a 3 GiB experimental reserve. On iOS,
it also checks the current process memory allowance. Nominal and fair thermal
states permit retention. If a check fails, the replay drops its reference to
the stage tensors and streams through the rest of the replay. The next replay
starts with a new budget decision.

The step telemetry includes `inner_budget_checks`, the lowest headroom seen
through the last policy check (`inner_min_headroom_bytes`), and, after fallback,
`inner_fallback` with `thermal` or `headroom`. Hit counters remain cumulative,
while `inner_retained_bytes` falls to zero. The 3 GiB reserve is based on the
Mac replay and needs device-specific validation before use in an app.

For 2–10 closed-loop replays in one process, pass a **new directory** as
the output and put `--repeat=N` last, after `--stream-inner-weights`,
`--retain-inner-mib=N` or `--adaptive-inner-weights`. The parent directory must exist.

```sh
"$CLI" --paint-denoise "$RUN/inputs/conditions.safetensors" \
  "$BUNDLES/paint-inner-unet-fp16.safetensors" "$CONFIG" "$RUN/series" \
  --retain-inner-mib=662 --repeat=3 > "$RUN/series.jsonl"
for round in 1 2 3; do
  python Hunyuan3DKit/fixtures/paint_denoise.py "$ORACLE" "$RUN/series/round-$round.safetensors" || exit 1
done
```

Each round reloads the fixture and model, resets the MLX peak and counters,
then releases the model and clears the MLX cache. Group JSON lines by the
one-based `round` field, including the 50 ms footprint samples. Compare
`round_start` and `round_released` for MLX memory and macOS thermal state.
Process events `start`, `complete` and `released` apply to the whole series.
The first error stops the series and preserves completed files. Use a new
directory for a retry.

All sequential modes keep the six-view Quality time projections at 36 rows.
Each branch processes 12 rows. The 16×16 stride-one 3×3 convolutions temporarily
use 16 rows to meet the MLX Metal Winograd input-size threshold. The 8×8
transformer uses 36 rows and keeps only the current branch's result. These
shapes reduce FP16 rounding differences from switching kernels across batches.

**Verified on M5 Pro, 48 GiB.** With the precise Metal build and frozen input
conditions, sequential streaming matched all 47 Python trajectory tensors byte
for byte on Robot and Aloe across 15 closed-loop steps. Sampled XNU peaks were
2247 and 2256 MiB, up from about 1692 MiB for the earlier sequential path that
missed the guidance tolerance. In the earlier batched replay, streaming reduced
peaks from 5038 to 3016 MiB and from 5005 to 2930 MiB. See the
[Paint experiment log](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/Paint-Engine-Alpha) for timing variation, native condition
errors and device coverage. The CLI reports 50 ms footprint samples plus MLX
metrics at stage boundaries. These peaks cover the replay process only.
For streaming, `load_end` marks initialization. Weight reads occur inside the steps.

### Paint VAE encoding and decoding

Use the Release build with `MTL_FAST_MATH=NO` above. The package compiles
`Resources/NormPow.metal` into the same `default.metallib` as the rasterizer.
The encoder uses this kernel to match the FP32 power operation in group normalization.
Use a fresh output filename for each invocation.

Use the same `IMAGES` and `ORACLE` as the denoising capture above. The Python
fixture packs `rgb` as UInt8 [13, 512, 512, 3] in reference, six-normal,
six-position order. It stores the scheduler's final `latent` separately
as FP16 [12, 4, 64, 64] in six-albedo, six-material order.

```sh
VAE="$BUNDLES/paint-vae-full-fp16.safetensors"
VAE_CONFIG="$HUNYUAN3D_ARTIFACTS_ROOT/Hunyuan3D-2.1-modelscope/hunyuan3d-paintpbr-v2-1/vae/config.json"
python Hunyuan3DKit/fixtures/paint_vae.py prepare "$IMAGES" "$ORACLE" "$VAE" "$VAE_CONFIG" "$RUN/vae"
RGB_INPUT="$RUN/vae/images.safetensors"
LATENT_INPUT="$RUN/vae/latents.safetensors"
"$CLI" --paint-vae-encode "$RGB_INPUT" "$VAE" "$VAE_CONFIG" "$RUN/encoded.safetensors"
"$CLI" --paint-vae-decode "$LATENT_INPUT" "$VAE" "$VAE_CONFIG" "$RUN/decoded.safetensors"
python Hunyuan3DKit/fixtures/paint_vae.py compare "$RUN/vae" "$RUN/encoded.safetensors" "$RUN/decoded.safetensors"
```

`PaintVAEEncoder.encode(rgb:)` evaluates each 512×512 view separately. The fixture
saves the scaled FP16 mean as `latent` [13, 4, 64, 64].
`PaintVAEDecoder.decode(latents:chunkSize:)` defaults to one view per chunk.
The fixture saves FP16 `decoded` and UInt8 `rgb`, both [12, 512, 512, 3].
The comparator verifies the capture hashes and requires NRMSE ≤ 0.01 and
cosine ≥ 0.9999 per view. It independently converts the Swift decoder output
to RGB8 and requires exact postprocessing. RGB8 MAE against Python is diagnostic.

### Paint geometry and rotary embeddings

Use the original `uv.npz` and straight-alpha `foreground.png` in `INPUT`, together
with the matching Quality captures from the VAE and denoising commands above.
The mesh archive must contain `vertices`, `faces` and `uv` in their original order.
The geometry command needs only the mesh, camera settings and foreground.

```sh
python Hunyuan3DKit/fixtures/paint_geometry.py prepare "$INPUT" "$RUN/mesh"
"$CLI" --paint-geometry "$RUN/mesh" "$RUN/geometry.safetensors" > "$RUN/geometry.jsonl"
python Hunyuan3DKit/fixtures/paint_geometry.py compare "$RUN/vae" "$RUN/inputs" "$RUN/geometry.safetensors"
"$CLI" --paint-vae-encode "$RUN/geometry.safetensors" "$VAE" "$VAE_CONFIG" "$RUN/native-encoded.safetensors"
python Hunyuan3DKit/fixtures/paint_vae.py compare "$RUN/vae" "$RUN/native-encoded.safetensors" "$RUN/decoded.safetensors"
```

Swift composites the foreground on white, renders six 1024² normal and position
pairs and resizes to 512². The condition kernels use the Quality rasterizer's fast
arithmetic. The same source also builds the precise kernels for baking.
Keep `MTL_FAST_MATH=NO` for the Release build. The comparator requires byte equality
for all 13 RGB8 views and the four FP32 cosine and sine pairs. The last command
checks the resulting VAE latents while reusing the earlier decoder output.

### Paint reference attention caches

Run the streamed reference UNet on the first of the thirteen encoded views.
It uses the reference text embedding and timestep zero. The output contains
sixteen FP16 caches, each with three CFG branches.

```sh
"$CLI" --paint-reference "$RUN/native-encoded.safetensors" \
  "$BUNDLES/paint-reference-unet-fp32.safetensors" "$BUNDLES/conditions.safetensors" \
  "$RUN/reference.safetensors" > "$RUN/reference.jsonl"
python Hunyuan3DKit/fixtures/paint_reference.py "$RUN/inputs/conditions.safetensors" \
  "$RUN/reference.safetensors"
```

The comparator checks all 48 branches individually at NRMSE ≤ 0.01 and
cosine ≥ 0.9999 and reports bitwise equality. Quality uses FP32 weights
and the precise `ReferenceGelu.metal` kernel. Its source notices ship in
`ReferenceGelu-LICENSE.txt`. The standalone command also accepts Bundle v2
`paint-reference-lean-fp16` for diagnostics. Both Robot and Aloe exceeded
the error limit with those weights.

### Paint DINOv2-Giant from RGB pixels

Use the same Quality capture and precise Release executable from above. New captures
include `reference.rgb8`, the packed RGB bytes from `reference.png`. For older captures,
use `Image.open(path).convert("RGB").tobytes()` in Pillow to extract the same 512 × 512
image. Pass a fresh output path on a local filesystem that supports hard links.

```sh
DINO="$HUNYUAN3D_ARTIFACTS_ROOT/dinov2-giant"
"$CLI" --paint-dino "$RUN/inputs/reference.rgb8" "$DINO/model.safetensors" \
  "$DINO/config.json" "$BUNDLES/conditions.safetensors" "$RUN/dino.safetensors" \
  > "$RUN/dino-telemetry.jsonl"
python Hunyuan3DKit/fixtures/paint_denoise.py "$RUN/inputs/conditions.safetensors" \
  "$RUN/dino.safetensors" --dino
```

The Swift fixture resizes to 256, crops the central 224 pixels, and records normalized
pixels, 257 hidden tokens and the three projected CFG branches. Shape and Paint share
the patch embedding, attention and residual path. Paint interpolates positional
embeddings in FP32 and uses SwiGLU. Its projector follows Python's fused linear
operation, including the bias on both zero-input branches. The CPU comparison
checks each projected branch against the live Quality capture at NRMSE ≤ 0.01 and
cosine ≥ 0.9999, and reports bitwise agreement separately.

For the experimental q8 path, build a fresh [Bundle v2](../experiments/apple-mobile-runtime/model-bundle-v2/)
with `--component dino-giant-q8`. Point `BUNDLE_V2` at its directory. The loader
checks the payload and configuration digests and requires 240 affine q8/g64
encoder projections. The position grid stays FP32 and the CFG projector stays FP16.

```sh
"$CLI" --paint-dino-q8 "$RUN/inputs/reference.rgb8" "$BUNDLE_V2" \
  "$BUNDLES/conditions.safetensors" "$RUN/dino-q8.safetensors" > "$RUN/dino-q8.jsonl"
python Hunyuan3DKit/fixtures/paint_denoise.py "$RUN/inputs/conditions.safetensors" \
  "$RUN/dino-q8.safetensors" --dino
```

This compares the quantized output to dense Quality. Aloe exceeded the projection
threshold. The separate [same-bundle Python and Swift results](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/Bundle-v2-Quantization)
include hidden tokens and all three CFG branches.

### Independent Paint Engine

Start with the `INPUT` directory from the geometry fixture and the corresponding
Quality capture. Use the same precise Release build and the `RUN`, `BUNDLES`,
`VAE`, `VAE_CONFIG`, `CONFIG` and `DINO` paths defined above. The packer takes only
the initial 12 FP16 noise rows from the trajectory. Swift receives the mesh,
foreground, noise, six fixed cameras and eight local model assets. Asset paths
can be absolute or relative to the JSON file.

```sh
python Hunyuan3DKit/fixtures/paint_engine.py prepare "$INPUT" "$RUN/inputs" "$RUN/engine-input"
python - "$RUN/assets.json" "$VAE" "$VAE_CONFIG" "$DINO" "$BUNDLES" "$CONFIG" <<'PY'
import json
import sys
from pathlib import Path

manifest, vae, config, dino, bundles, scheduler = map(Path, sys.argv[1:])
assets = dict(vae=vae, vae_config=config, dino=dino / "model.safetensors",
              dino_config=dino / "config.json", conditions=bundles / "conditions.safetensors",
              reference_unet=bundles / "paint-reference-unet-fp32.safetensors",
              inner_unet=bundles / "paint-inner-unet-fp16.safetensors", scheduler=scheduler)
with manifest.open("x") as output:
    json.dump({key: str(path.resolve(strict=True)) for key, path in assets.items()}, output, indent=2)
PY
"$CLI" --paint-engine "$RUN/engine-input" "$RUN/assets.json" "$RUN/engine-output" > "$RUN/engine.jsonl"
python Hunyuan3DKit/fixtures/paint_engine.py compare "$RUN/inputs" "$RUN/engine-input" "$RUN/engine-output"
```

The engine renders the geometry conditions, encodes 13 views, runs DINO and the
FP32 reference UNet, then computes rotary embeddings. It streams the FP16 Inner
UNet across three sequential CFG branches for 15 steps. It decodes 12 views and
exports `paint.glb`, two raw atlases and a coverage mask. Use fresh directories for
each run. The default command saves conditions and diffusion snapshots.

For the same trajectory as the [iOS validation host](../experiments/apple-mobile-runtime/memory-probe/README.md#iphone-上的-paint-验收),
append `--capture-trajectory`. This retains three tensors per step and writes
them with the timesteps and sigmas to a third file. Check the 75 metrics on CPU.

```sh
"$CLI" --paint-engine "$RUN/engine-input" "$RUN/assets.json" "$RUN/trace-output" \
  --capture-trajectory > "$RUN/trace.jsonl"
python Hunyuan3DKit/fixtures/paint_engine.py compare "$RUN/inputs" "$RUN/engine-input" \
  "$RUN/trace-output" --require-trajectory
```

The engine comparison requires bitwise agreement for all 27 conditions and the final
latent. Use `--require-trajectory` when the run must include a trace. Whenever a trace
is present, the comparator checks its 47 keys, the timesteps and sigmas, and the
byte-for-byte match between the last latent and the decoder input. It reports the
75 metrics under `trajectory.metrics`. Every step must meet NRMSE ≤ 0.01 and
cosine similarity ≥ 0.9999 for all three noise predictions, guided noise and latent.
It also checks the RGB layout, mesh and UV order, embedded textures and
coverage mask. Supply `--reference-coverage PATH` to check IoU ≥ 0.995.
The [Paint acceptance report](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/Paint-Engine-Alpha)
records separate image comparisons, atlas errors and seam measurements.

The engine defaults to the Quality policy and rejects mixed or quantized model
manifests. The explicit Balanced q8 policy uses the DINO q8 bundle, the FP16
Reference UNet bundle and the Inner UNet q8 bundle together:

```sh
"$CLI" --paint-engine "$RUN/engine-input" "$RUN/assets-q8.json" "$RUN/q8-output" \
  --balanced-q8 > "$RUN/q8.jsonl"
```

Balanced q8 remains opt-in. Its measured combination exceeds the strict trajectory
gate documented in [the policy closeout](../docs/research/apple-mobile-runtime/52-balanced-policy-closeout-20270101.md),
so it must not be used as the default Quality path.

To isolate DINO q8 in a full run, copy `assets.json` and replace both `dino`
and `dino_config` with a single `dino_q8_manifest` pointing to the bundle's
regular `manifest.json`. Keep the other six entries and use a fresh output
directory. The iOS fixture requires relative paths within Documents.
Only `paint_dino` changed among the 27 conditions on Robot and Aloe.
Both 15-step trajectories exceeded the Quality limits. Aloe passed the
final product checks and Robot exceeded the latent and material thresholds.

To isolate Inner UNet q8, build the optional
[`paint-inner-q8-transformers` bundle](../experiments/apple-mobile-runtime/model-bundle-v2/README.md).
In a separate copy of the dense assets file, replace `inner_unet` with
`inner_unet_q8_manifest` pointing to its regular `manifest.json`.
Keep DINO and all other assets fixed. The engine verifies the payload once
before denoising and streams the weights by stage for each CFG branch.
This diagnostic packs 480 transformer projections. The dense FP16 Inner UNet
remains the Quality choice. Both q8 samples exceeded the final latent limit.

To compare reference precision, keep the Quality `reference_unet` path for
the original lean FP32 weights. For a diagnostic run, replace that key in a
copy of the assets file with `reference_unet_fp16_manifest` pointing to a
Bundle v2 `manifest.json` containing `paint-reference-lean-fp16`. The reader
checks the checksum, source schema and all 686 tensor layouts before use.
The two keys are mutually exclusive. Capture and compare all 15 steps even
when the exported textures pass.

For the combined experiment, build a single bundle using the
[offline converter](../experiments/apple-mobile-runtime/model-bundle-v2/README.md)
and point all three manifest keys above to the same file.

```sh
python experiments/apple-mobile-runtime/model-bundle-v2/convert.py \
  --artifacts artifacts --output "$RUN/paint-bundle" \
  --component dino-giant-q8 --component paint-inner-q8-transformers \
  --component paint-reference-lean-fp16
python experiments/apple-mobile-runtime/model-bundle-v2/verify.py \
  "$RUN/paint-bundle" --artifacts artifacts
```

### Isolating Paint conditioning errors

For a paired CPU experiment, set `NATIVE` to an independently captured
`conditions.safetensors` from the same case. A candidate snapshot needs the same
27 tensors as the Quality capture above. Check image hashes, camera order, weights
and initial noise before pairing the files. Identical text and noise alone cannot
establish that two snapshots describe the same object.

```sh
python Hunyuan3DKit/fixtures/paint_conditions.py \
  "$NATIVE" "$RUN/inputs/conditions.safetensors" "$RUN/mixed" \
  --replace geometry reference > "$RUN/substitution.json"
"$CLI" --paint-denoise "$RUN/mixed/conditions.safetensors" \
  "$BUNDLES/paint-inner-unet-fp16.safetensors" "$CONFIG" "$RUN/mixed-output.safetensors" \
  --batched-stream-inner-weights
python Hunyuan3DKit/fixtures/paint_denoise.py "$ORACLE" "$RUN/mixed-output.safetensors"
```

Choose a new directory per substitution. `geometry` replaces the eight normal
and position channels, `reference` the 16 Ref UNet caches, `dino` the three
projected branches, and `rotary` the four RoPE pairs. The tool checks shape,
dtype, finite values and byte-identical initial latents and text. Its JSON
records both input hashes, the output hash and the keys that actually changed.
Replay the untouched candidate with the same binary and flags for the control.
To isolate the encoder, hold the 13 RGB8 images and all RoPE tensors fixed.
For native rendering, geometry includes any pixel differences introduced before encoding.

### Bake six fixed view pairs into a PBR GLB

Use a completed macOS Quality output directory containing `textured_mlx_torchfree.glb`
and `paint_views/generated_0.png` through `generated_11.png`. From the repository
root, run the Release BlockParity executable built above. Choose new directories
for the fixture and the bake.

```sh
python -B Hunyuan3DKit/fixtures/paint_bake.py prepare "$QUALITY_OUTPUT" "$FIXTURE"
"$CLI" --paint-bake "$FIXTURE" "$BAKE" > "$RUN/bake.jsonl"
python -B Hunyuan3DKit/fixtures/paint_bake.py verify "$FIXTURE" "$BAKE"
```

The fixture reads the exported mesh, including rounding from the OBJ conversion.
For an exact replay, append `--uv "$INPUT/uv.npz"` to `prepare` to supply the original
vertices, faces and UV coordinates. The first six RGB8 images contain color and
the next six contain material channels in the same camera order.

The Swift path uses the package's compiled Metal rasterizer, native visibility
filters and mesh and UV inpainting. It writes `paint.glb`, two 1024² raw RGB8
atlases and a 2048² coverage mask. The structural check compares ordered triangle
positions and UVs with the fixture, verifies the nonempty mask, and compares the
two embedded PNGs with the raw atlases, including roughness in green and metallic
in blue. Append `--reference-coverage "$ORACLE/coverage.u8"` to `verify` to require
coverage IoU of at least 0.995. Texture quality and seam changes require a separate
comparison with independently baked Python atlases from the same input views.

This package is scoped to the checkout. Full Paint, production surface extraction and decimation have separate acceptance gates.
