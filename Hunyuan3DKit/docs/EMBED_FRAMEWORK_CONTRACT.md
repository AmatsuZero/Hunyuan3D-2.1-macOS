# Hunyuan3DKit Embed-Only Dynamic Framework Integration Contract

This document defines the Phase 1 integration contract for wrapping `Hunyuan3DKit` inside an optional `Embed Only` dynamic framework (e.g. `ODAIKitHunyuan3DRuntime.framework`, loaded via `dlopen` + versioned C ABI) to avoid conflicts with a host app's `mlx-swift` version.

## 1. Platform & Dependency Pins

- `Package.swift` `platforms`: `[.macOS(.v14), .iOS(.v17)]`
- `cxxLanguageStandard`: `.cxx17`
- `mlx-swift`: `exact: "0.33.1"` (underlying MLX `0.32.5`)
- **Symbol isolation (required)**: Because `ODAIKitHunyuan3DRuntime.framework` embeds `mlx-swift 0.33.1` statically/from source, export **only** your versioned `odai_h3d_*` C ABI symbols (use `-exported_symbols_list` and load with `dlopen(..., RTLD_LOCAL)`). Verify with `nm -gU` that zero `mlx` / `Cmlx` / Swift symbols leak out.

## 2. Required Resource Bundle & Metal Flags

SwiftPM produces `Hunyuan3DKit_Hunyuan3DKit.bundle`:

- **Bundle root**: `default.metallib` compiled for the target SDK via:
  ```bash
  bash Hunyuan3DKit/fixtures/build_paint_metallib.sh iphoneos <output>/default.metallib
  ```
  Target is `air64-apple-ios17.0`. **Do NOT place any `default.metallib` inside `Resources/`** — PR #160 fixed a shadowing bug where CFBundle resolved `Resources/default.metallib` ahead of the root library (`Blocks.swift` now checks `bundleURL/default.metallib` first, and `prepare_paint_app.sh` strips stale nested copies).
- **`Resources/`**:
  - `ConditionRaster.metal`
  - `NormPow.metal`
  - `ReferenceGelu.metal`
  - `ReferenceGelu-LICENSE.txt` (required third-party license notice)
  - `RoPE.metal`
  - `rasterizer.metal`
- **Fast-math flag**: Do **not** set global `MTL_FAST_MATH=NO`. `build_paint_metallib.sh` specifically compiles `NormPow.metal`, `RoPE.metal`, `ReferenceGelu.metal` (and MLX `layer_norm.metal` when merged) with `-fno-fast-math`.

## 3. Recommended On-Disk Model Layout (Bundle v2)

Store models outside the app bundle under `Application Support/Models/hunyuan3d/`:

```text
Application Support/Models/hunyuan3d/
  shape/
    manifest.json
    shape-conditioner-dinov2l-float16.safetensors   (~583 MB)
    shape-dit-q8-blocks-only.safetensors            (3,274,439,513 B)
    shape-vae-decoder-float16.safetensors           (~409 MB)
  paint/   # Phase 2 optional (~9.65 GB dense)
    vae.safetensors / vae_config.json
    dino.safetensors / dino_config.json
    conditions.safetensors
    reference_unet.safetensors
    inner_unet.safetensors
    scheduler.json
```

- Validate Shape payloads with `ShapeBundle.validate(at:)` (`public`, defaults to `.q8`; `.q4` available via `validate(at:dit:)`).
- Validate downloads and enforce **1.5× disk headroom** + region policy (`EU` / `GB` / `KR` excluded) via `ModelPackageManager` and `ResumableModelDownloader` (`public`, zero third-party deps).

## 4. Phase 1 Public API & Lifecycle Contract

- **Entry points**:
  - `ShapeOnly.generate(bundle:imageURL:config:autoSegment:availableMemoryBytes:isCancelled:progress:)`
  - `ShapeOnly.generate(bundle:image:config:autoSegment:availableMemoryBytes:isCancelled:progress:)`
  - Defaults: `ShapeConfig(steps: 15, resolution: 32, seed: 42, expertRows: .compact, precision: .q8, minAvailableMemoryBytes: 512 * 1024 * 1024)`.
  - `resolution` must be in `16...80`, `steps` in `1...100`.
- **Foreground segmentation**: `ForegroundSegmenter.segment(image:)` / `segment(imageURL:)` uses iOS 17+/macOS 14+ `VNGenerateForegroundInstanceMaskRequest` (zero model weights). Existing alpha mattes (`min < 255 && max > 0`) are preserved untouched.
- **Single-task concurrency**: Only **one** Shape/Paint generation may run per process at a time; concurrent calls throw `ShapeEngineError.busy`.
- **Cancellation & memory release**: `isCancelled` and `availableMemoryBytes` are checked at every stage/step/chunk boundary. `defer { Memory.clearCache() }` runs on success, cancellation, and error.
- **Structured errors (`ShapeEngineError`)**: `missingFile`, `invalidBundle`, `invalidInput`, `visionUnavailable`, `insufficientMemory`, `cancelled`, `busy`, `runtimeFailure`.
- **Simulator limits**:
  - `loadRasterizer` throws on `targetEnvironment(simulator)`.
  - `ForegroundSegmenter` throws `ShapeEngineError.visionUnavailable` on iOS Simulator.
  - All MLX GPU acceptance must run on physical devices (with `com.apple.developer.kernel.increased-memory-limit` entitlement).

## 5. Verified Physical-Device Reference Envelope

| Device | RAM / Initial Avail | Shape-only (stop) | Full Shape+Paint E2E | E2E Peak XNU / Min Avail |
|---|---|---|---|---|
| `iPhone 16 Pro Max` (non-NAX `g16p`) | 8 GB / ~`6.0 GiB` | `747 s` (`748 MiB`) | `1,914 s` (`32m`) | `2,413 MiB` / `3,731 MiB` |
| `UGH iPhone Duo` (NAX `g19p`) | 12 GB / ~`6.0 GiB` | — | `528 s` (`8m48s`) | `2,573 MiB` / `3,571 MiB` |
| `iPad Air 11" (M4)` (non-NAX) | 12 GB / `12.0 GiB` | — | `1,059 s` (`17m39s`) | `2,445 MiB` / `9,843 MiB` |

All three runs recorded `compressed=0`, zero memory warnings, and `final mlxCacheBytes=0`.

## 6. Third-Party Licenses & Compliance

- **Tencent Hunyuan 3D 2.1 Community License** (`LICENSE`): excludes **EU / UK / KR**; MAU > 1M requires separate commercial license; no training other AI models; requires attribution and no-endorsement disclosure.
- **CreativeML Open RAIL++-M** (`Notice.txt`): pass-through usage restrictions required for end users.
- `ReferenceGelu-LICENSE.txt`, DINOv2 (Apache 2.0), OpenCV (Apache 2.0) / Intel BSD, `mlx`/`mlx-swift`/`xatlas` (MIT). **Zero GPL components** on mobile (`pymeshlab` stays macOS-only).

## 7. Phase 2 Public API Surface (Paint + Native Geometry + Offline E2E)

- **Mesh cleanup & simplification (MIT `meshoptimizer` v0.22)**: `PaintMeshSimplify.simplify(surface:targetFaceCount:targetError:)` (C ABI `h3d_mesh_simplify` / `h3d_mesh_simplify_free`, zero GPL). Optional via `OfflinePipeline.Request.targetFaceCount` (skipped by default so low-res `res=32` ~`7.8k`-face parity is unchanged).
- **UV parameterization (MIT `xatlas`)**: `PaintUVUnwrap.unwrap(surface:)` (`public`, `0.23–0.30 s` on physical devices).
- **White-background reference composer**: `ForegroundSegmenter.compositeOnWhite(_:size:)` (defaults to `512×512×3` RGB8 matching `PaintEngine`).
- **Paint bundle validation**: `PaintBundle.validate(at:)` validates all 8 dense Quality files (non-symlink, non-empty regular files) and produces `PaintEngine.Assets(bundle:)`.
- **Public Paint & E2E APIs**: `PaintEngine` (`ExecutionPolicy.quality` default; `.balancedQ8` opt-in), `PaintTextureBaker` (`ViewPair`, `Atlas`), `PaintPBRExport.writeGLB`, and `OfflinePipeline` (protected by `ShapeEngineGate` + `defer { Memory.clearCache() }`).
- **Bundle-first E2E overload (`hunyuan3dkit-v1.0.1`)**: `OfflinePipeline.run(device:shapeBundle:image:shapeConfig:autoSegment:paintBundle:...)` defaults to the verified `compact` MoE + `q8` Shape path with automatic `Vision` segmentation and `512×512` white-background compositing, while preserving the original `Request` overload for Issue #25 parity.
