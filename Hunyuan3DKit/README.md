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

Fixture creation extracts actual checkpoint tensors and generates deterministic short inputs. The Paint fixture exercises two views and two PBR streams with RoPE. The Python oracle used CPU and mlx-swift ran on the default Metal device. **Verified** on M5 Pro for these fixtures, with NRMSE 0.001816 for Shape and 0.000612 for Paint against the preselected 0.01 gate. The [raw comparison](fixtures/parity.json) and [Metal load log](fixtures/swift-parity.log) include the tensor metrics and the loaded kernel names. Four texture operators and the mesh smoothing core compiled for arm64 iOS 17. Metal load on the host is independent of device execution and rasterizer output agreement.

The initial [macOS build](swift-macos-build-final.log) and [generic iOS build](swift-ios-build.log) used a local checkout of the exact 0.33.1 tag and its pinned submodules. The final [macOS build](swift-macos-pinned-build.log) and [generic iOS Increased build](../experiments/apple-mobile-runtime/memory-probe/evidence/increased-final-unsigned-build.log) resolved the remote dependency declared in the worktree manifests. The [macOS rerun](fixtures/pinned-parity.json) produced identical bytes for each output tensor. Safetensors stored the tensors in a different order, yielding a different file hash. The [native geometry fixture](fixtures/native-geometry-parity.json) verifies RGB and mask parity against the existing pybind11 implementation for a 40,000-face mesh.

The signed iOS MemoryProbe linked this package and the remote 0.33.1 dependency from the package manifest. Its shared block fixture loaded the same checkpoint tensors and matched Python with Shape and Paint NRMSE 0.001801 and 0.000614. The result and build receipt are in the [device evidence](../experiments/apple-mobile-runtime/memory-probe/evidence/device-block-parity-01/).

The [rasterizer fixture](fixtures/RasterizerFixture.swift) is shared by the macOS CLI below and the iPhone MemoryProbe. Both produced six covered pixels and zero barycentric error on the same overlapping equal-depth triangle fixture. See the [macOS receipt](fixtures/rasterizer-macos.json) and [iPhone receipt](../experiments/apple-mobile-runtime/memory-probe/evidence/device-rasterizer-fixture-01/rasterizer-fixture.jsonl).

```sh
xcrun swiftc Hunyuan3DKit/fixtures/RasterizerFixture.swift \
  Hunyuan3DKit/fixtures/run_rasterizer_fixture.swift -o /tmp/hunyuan-rasterizer-fixture
/tmp/hunyuan-rasterizer-fixture Hunyuan3DKit/Sources/Hunyuan3DKit/Resources/rasterizer-macos.metallib
```

## Shape Only

`ShapeOnly.generate` accepts a segmented foreground image and reads local DINOv2-Large, Shape DiT q8 and Shape VAE files. It uses the native resize kernels, sequential CFG and per-block SafeTensors evaluation. The DINOv2-Large conditioner belongs to Shape. Paint uses the separate DINOv2-Giant checkpoint. The Shape exporter uses a dense 32-cell grid by default for the test configuration, cached VAE keys and values, and marching tetrahedra. Geometry acceptance for this PoC covers a valid finite GLB, watertightness, winding and positive volume. The macOS production Shape pipeline uses hierarchical sampling and Lewiner Marching Cubes.

To create an isolated run directory from the repository root, use a fresh path and the immutable Bundle v2 output. `FOREGROUND` should point to the RGBA foreground from the macOS run. Use `xcodebuild` from `Hunyuan3DKit/` as in the build receipt.

```sh
"$PYTHON" Hunyuan3DKit/fixtures/shape_port.py prepare "$RUN" \
  --bundle "$BUNDLE_V2" --foreground "$FOREGROUND" --steps 15 --resolution 32
"$BLOCK_PARITY" --shape-generate "$RUN" "$RUN/shape.glb"
"$PYTHON" Hunyuan3DKit/fixtures/shape_port.py check-glb "$RUN/shape.glb"
```

`shape_packed.py` creates a single-block or full first-prediction oracle from the Bundle v2 payload, with SHA-256 and affine grouping verified before making the fixture. Use `BlockParity --packed-block` or `--packed-prediction` and then `shape_packed.py compare`. The existing unquantized Paint and Shape fixture retains its original CLI. Raw build, parity, device and geometry evidence is in [shape-only-01](fixtures/evidence/shape-only-01/).

**Verified on M5 Pro.** The full 21-block q8 prediction at timestep zero matched Python MLX at NRMSE 0.000593. The DINOv2-Large conditioner matched at 0.002363 with identical pixel tensors and 0.005793 starting from the same RGBA foreground. The Shape VAE matched at 0.001129 for the decoded latent and 0.000217 for occupancy logits across 729 fixed queries. All query signs agreed. To reproduce VAE parity, prepare a run with `shape_port.py prepare --latents`, run `BlockParity --shape-vae-parity "$RUN" "$RUN/swift-vae.safetensors"`, then run `shape_port.py compare-vae "$RUN"`. See the [raw parity receipts](fixtures/evidence/shape-only-01/).

**Verified on iPhone 16 Pro Max.** Baseline generated the [robot GLB](fixtures/evidence/shape-only-01/shape.glb) from a segmented RGBA input using three local checkpoints. The 15-step run took 820.54 seconds. The stage-sampled XNU peak was 740.08 MiB and the MLX allocator peak was 1,169.03 MiB. The mesh contained 20,360 triangles and passed watertightness, winding and positive-volume checks. Comparison with the separate 30-step macOS Python pipeline shows visible detail loss and four-view silhouette IoU of 0.854–0.903. See the [device summary](fixtures/evidence/shape-only-01/device-shape-summary.json), [geometry report](fixtures/evidence/shape-only-01/device-shape-geometry.json) and [contact sheet](fixtures/evidence/shape-only-01/device-shape-four-views.png).

This package is scoped to the checkout. Full Paint, production surface extraction and decimation have separate acceptance gates.

## Paint Engine integration status

The Paint Engine sources and fixture entry points are now present in this
checkout. The engine covers geometry conditioning, Paint VAE encode/decode,
DINOv2-Giant conditioning, lean Reference UNet cache generation, sequential
Inner UNet CFG, UniPC scheduling, texture baking and PBR GLB export. It shares
`ModelWeights`, native geometry and texture processing with Shape Only.

The AOT Paint kernels are source-controlled MSL. Generate the platform bundle
locally after installing Apple's MetalToolchain:

```sh
Hunyuan3DKit/fixtures/build_paint_metallib.sh macos
Hunyuan3DKit/fixtures/build_paint_metallib.sh iphoneos
```

When the SwiftPM network is unavailable, build `BlockParity` from local cached
dependencies without changing this package manifest:

```sh
Hunyuan3DKit/fixtures/build_blockparity_local.sh macos /tmp/BlockParity
Hunyuan3DKit/fixtures/build_blockparity_local.sh iphoneos /tmp/BlockParity-iPhoneOS
```

The script expects the `mlx-swift 0.33.1` and `swift-numerics 1.1.1` checkouts
under the standard SwiftPM cache paths, or the two environment overrides shown
in the script usage.

The native C/C++ targets can be checked independently of MLX and Metal. This
uses a temporary SwiftPM manifest with the same source directories and the
requested SDK target:

```sh
Hunyuan3DKit/fixtures/build_native_targets_local.sh macos
Hunyuan3DKit/fixtures/build_native_targets_local.sh iphoneos
```

It produces `TextureProcessing` and `NativeGeometry` static libraries for the
selected platform and leaves the main package manifest untouched.

Both commands write the generated `Sources/Hunyuan3DKit/Resources/default.metallib`,
which is ignored by git. The current checkout has not claimed a new Paint
replay from this port until the MetalToolchain is available and the resulting
macOS and iPhone fixtures have been run.

Rasterizer execution is supported on macOS and physical iOS devices. iOS
Simulator builds fail fast because this checkout does not ship a simulator
rasterizer metallib.

### Public Paint API

The shared package exposes `PaintEngine` for external macOS, iOS and visionOS targets. Construct `PaintEngine.Assets` with dense or bundle-backed `PaintDINOCondition.Source`, `PaintReferenceUNet.Source` and `PaintInnerUNet.Source`, then call `PaintEngine.generate`. The returned `PaintEngine.Output` contains decoded six-view RGB8 pixels, final latents and the baked PBR atlas. Model loading, sequential CFG and cache residency remain internal to the package.

The public API is source-compatible across the declared platforms. Full runtime linking still requires the local MLX Swift dependency and generated AOT `default.metallib`.

Before an Archive or consumer integration, run the read-only delivery preflight
from the repository root. It records the declared platform minimums, the MSL
source inventory, whether `default.metallib` was generated, and whether any
`*.metallib` is accidentally tracked by Git. Passing `--app` additionally
checks the app `Info.plist`, `vtool -show-build`, `otool -l`, and `otool -L`
without rewriting Mach-O metadata.

```sh
python experiments/apple-mobile-runtime/preflight/check_hunyuan3dkit_delivery.py \
  --require-metallib \
  --json-out experiments/apple-mobile-runtime/evidence/delivery-preflight.json
```
