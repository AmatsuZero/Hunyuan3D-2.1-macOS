# macOS Standalone Torch-Free MLX Runtime (Hunyuan3D-2.1)

This guide documents the default macOS Apple Silicon MLX runtime. It executes end-to-end Image → Shape GLB → Textured PBR GLB without PyTorch, Torchvision, Diffusers, Transformers, or `libtorch`-linked extensions. The Torch/MPS runtime remains available as an explicit option in `.venv-torch-runtime`.

## Supported Scope

- **Hardware / OS**: Apple Silicon macOS with Metal (`mlx==0.32.4`, verified on Apple M5 Pro / 48 GB unified memory, macOS 27.2.1).
- **Models**:
  - Shape: `hunyuan3d-dit-v2-1` (DINOv2-Large 518px conditioner + 21-block/6-MoE DiT + FlowMatch Euler) and `hunyuan3d-vae-v2-1` (post_kl + 16-layer Transformer + KV-cached CrossAttentionDecoder + hierarchical octree Marching Cubes).
  - Paint: `hunyuan3d-paintpbr-v2-1` (AutoencoderKL encoder/decoder + learned text CLIP embeddings + dual-stream reference UNet fp32 + inner 2.5D UNet fp16 + 3-branch camera-scaled CFG + 15-step UniPC) and `facebook/dinov2-giant`.
  - Renderer / Baker: Native Metal compute shader rasterizer (`custom_rasterizer/metal_rasterizer.py`, `rasterizer.metal`) + `MLXMeshRender` + pure C++/pybind11 `mesh_inpaint_processor` (zero `libtorch` link) + standalone C++ Navier-Stokes UV inpaint + trimesh glTF PBR GLB export.
- **Verified Configuration**: Single reference image → Shape (30 FlowMatch steps, guidance 5.0, octree 128/256) → Remesh 40k + xatlas UV → 6 orthographic views (`azims=[0,90,180,270,0,180]`, `elevs=[0,0,0,0,90,-90]`, 512px diffusion, 15 UniPC steps, guidance 3.0) → 1024px render / 2048px UV bake (downsampled to 1024px PBR maps).
- **Unsupported / Unclaimed**: Multi-view shape conditioning, FlashVDM top-k adaptive KV selection, `diso` DMC extraction, CUDA/Linux execution, and RealESRGAN default switching (R2 MLX RealESRGAN remains opt-in at ~2.3–2.5x slower than Torch/MPS).

## Step 1: Offline Weight Conversion (uses Torch venv once)

If the bundles are already installed, skip to [environment setup](#step-2-standalone-torch-free-environment-setup). Otherwise, explicitly prepare the Torch conversion environment once from the repository root:

```sh
uv run --no-project --python 3.11.16 tools/setup_torch_runtime.py
```

The conversion commands use `.venv-torch-runtime/bin/python`. The converters refuse to overwrite an existing output.

```sh
ARTIFACTS="${HUNYUAN3D_ARTIFACTS_ROOT:-./artifacts}"
CONVERSION_PYTHON=".venv-torch-runtime/bin/python"
MODELS="$ARTIFACTS/Hunyuan3D-2.1-modelscope"
BUNDLE_ROOT="${HUNYUAN3D_MLX_BUNDLES:-$ARTIFACTS/mlx-bundles}"
BUNDLES="$BUNDLE_ROOT/paint"
SHAPE_BUNDLES="$BUNDLE_ROOT/shape"

# 1. Paint inner UNet (1054 params, fp16) & reference UNet (686 params, fp32)
uv run --no-project --python "$CONVERSION_PYTHON" tools/quality_demo/convert_mlx_weight_bundle.py \
  --checkpoint "$MODELS/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin" \
  --config "$MODELS/hunyuan3d-paintpbr-v2-1/unet/config.json" \
  --output "$BUNDLES/paint-inner-unet-fp16.safetensors" \
  --manifest "$BUNDLES/paint-inner-unet-fp16.json" --dtype float16

uv run --no-project --python "$CONVERSION_PYTHON" tools/quality_demo/convert_mlx_reference_bundle.py \
  --checkpoint "$MODELS/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin" \
  --config "$MODELS/hunyuan3d-paintpbr-v2-1/unet/config.json" \
  --output "$BUNDLES/paint-reference-unet-fp32.safetensors" \
  --manifest "$BUNDLES/paint-reference-unet-fp32.json" --dtype float32

# 2. Paint condition bundle (7 outer tensors) & full Paint VAE (248 params, fp16)
uv run --no-project --python "$CONVERSION_PYTHON" tools/quality_demo/convert_mlx_condition_bundle.py \
  --checkpoint "$MODELS/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin" \
  --config "$MODELS/hunyuan3d-paintpbr-v2-1/unet/config.json" \
  --output "$BUNDLES/conditions.safetensors" --manifest "$BUNDLES/conditions.json"
uv run --no-project --python "$CONVERSION_PYTHON" tools/quality_demo/convert_mlx_paint_vae.py \
  --checkpoint "$MODELS/hunyuan3d-paintpbr-v2-1/vae/diffusion_pytorch_model.bin" \
  --config "$MODELS/hunyuan3d-paintpbr-v2-1/vae/config.json" \
  --bundle "$BUNDLES/paint-vae-full-fp16.safetensors" \
  --manifest "$BUNDLES/paint-vae-full-fp16.json" --dtype float16 --part full

# 3. Shape conditioner (439 params), DiT (752 params), and VAE decoder (266 params)
uv run --no-project --python "$CONVERSION_PYTHON" tools/quality_demo/convert_mlx_shape_bundles.py \
  --models-root "$MODELS" --output-dir "$SHAPE_BUNDLES" --dtype float16
```

`dinov2-giant/model.safetensors` is loaded directly by `hy3dpaint/mlx_dinov2.py` without offline conversion.

## Step 2: Standalone Torch-Free Environment Setup

```sh
uv run --no-project --python 3.11.16 tools/setup_mlx_runtime.py --with-ui
```

Run setup from the checkout root. The setup tool creates or refreshes `.venv` by default. Add
`--with-ui` for Gradio. It selects `mlx-runtime` without default groups and uses exact sync, then
audits Python 3.11/macOS arm64 and rejects any remaining Torch, Torchvision, Diffusers, or
Transformers packages. The tool checks model weights but does not download them or convert
checkpoints.

A fresh default install (including `--with-ui`) does not install OpenCV. The setup requires the Xcode Command Line Tools to compile the C and C++ image operators. It installs `lib/hunyuan3d_mlx_image_ops.dylib` in the selected environment after checking its system linkage and six entry points. Shape and Paint inference still use the Apple GPU; the image operators use the CPU and Accelerate. The native kernels accept dimensions up to 8192 pixels per side; resize larger source images first.

### Update an existing standalone environment

Exact sync removes packages outside the selected MLX groups. For a dedicated MLX + UI environment using Apple Vision, preview the changes first, then sync the same groups:

```sh
UV_PROJECT_ENVIRONMENT=.venv uv sync --locked --no-default-groups --group mlx-runtime --group ui --dry-run
UV_PROJECT_ENVIRONMENT=.venv uv sync --locked --no-default-groups --group mlx-runtime --group ui
```

Omit `--group ui` on both lines for CLI only. If you explicitly use ONNX, add `--group foreground-onnx` to both; it can bring OpenCV back. Keep `UV_PROJECT_ENVIRONMENT` set for each command. The root project still declares Torch as uv's cross-platform default group, so on macOS use the setup script or pass `--no-default-groups --group mlx-runtime` explicitly. Use `uv run --no-sync` to launch the prepared runtime without adding default groups. To build the native operators for the current checkout after syncing:

```sh
uv run --no-project --python 3.11.16 tools/setup_mlx_runtime.py --env .venv --build-only
```

The build-only command does not add or remove Python packages. To use a custom environment, pass its path as `--env` during setup. In the launch commands below, set `UV_PROJECT_ENVIRONMENT` to the same path and pass `--mlx-env /path/to/new-venv` to select it. Selecting `--backend torch` from the macOS launcher creates `.venv-torch-runtime` on first use. The app setup includes Gradio when needed.

Setup checks the long-lived artifact root before syncing and atomically builds the pure C++/pybind11
`mesh_inpaint_processor` only after `otool -L` confirms the candidate has no libtorch/c10/ATen
link. A different-extension-ABI binary is preserved and causes a fail-closed error. Useful explicit
options are `--with-ui`, `--skip-model-check`, `--skip-sync`, and `--build-only`. The default macOS environment uses Apple's Vision framework and does not install rembg, ONNX Runtime, or U2NET weights. To reproduce an ONNX run, add `--with-onnx`; `--download-foreground-model u2net` (or `u2netp`) also selects this group and pre-caches the model with rembg's checksum verification.

## Step 3: End-to-End Inference (Image → Shape GLB → Textured PBR GLB)

The runner now discovers the long-lived local models automatically. Its default
artifact root is the in-project, git-ignored `artifacts/` directory at the
repository root, with MLX bundles expected at
`artifacts/mlx-bundles/shape/` and `artifacts/mlx-bundles/paint/`. Override the
whole artifact root with `HUNYUAN3D_ARTIFACTS_ROOT`, or only the `mlx-bundles`
root with `HUNYUAN3D_MLX_BUNDLES`. Each of the path flags below is still supported and
takes precedence over those environment variables. Before creating an output
directory or loading a model, the runner validates all required safetensors and
configuration files and reports every missing path together.

```sh
UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync cli \
  --image assets/demo.png \
  --output-dir ./mlx-output  # choose a new directory for each run
```

Foreground processing runs once. Shape and paint consume the same EXIF-normalized RGBA image, saved as `foreground.png`. With `--foreground auto`, a meaningful alpha matte is kept; an opaque input goes through subject extraction. Use `always` to regenerate the matte or `never` to keep the input. The report records the action, provider, timing and image hash. An empty result is an error.

| Foreground engine | Availability | Dependencies |
| --- | --- | --- |
| `--foreground-model auto` or `vision` on macOS | Vision foreground instance masks on macOS 14+. The system chooses the compute device. | PyObjC Vision bridge; no separate segmentation weights. |
| `--foreground-model u2net` or `u2netp` on macOS | Explicit compatibility option for reproducing earlier runs. | Install with `tools/setup_mlx_runtime.py --with-onnx`; rembg uses ONNX Runtime CPU and caches weights under `U2NET_HOME` or the artifact root's `rembg/`. |

Vision selects all detected foreground instances. If it finds no subject, supply a cutout, use `--foreground never`, or explicitly select an installed ONNX model. There is no silent engine change.

The shared `foreground` uv group selects rembg and ONNX Runtime on Windows x64. Use `uv sync --locked --only-group foreground --inexact` for **foreground processing alone**. The standalone 3D generator requires Apple Silicon; for Windows 3D generation follow the CUDA installation in the README. Windows and Linux x86_64 keep the existing CUDA setup and Torch defaults.

For a browser UI, use the environment prepared with `--with-ui` in Step 2:

```sh
UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync app --port 8080
```

Here `--no-sync` runs the already-installed console scripts. On Apple Silicon, the launcher selects
this MLX runtime by default. Both entrypoints accept `--mlx-python PATH` or `--mlx-env PATH` to
select a different standalone environment; `HUNYUAN3D_MLX_PYTHON` supplies a process-level default.
Without an override the launcher uses `.venv`. It preserves the venv `bin/python` symlink instead of
resolving it to its base interpreter. Select the Torch/MPS runtime explicitly with `--backend torch`.
The launcher selects this MLX runtime by default only on Apple Silicon macOS. Windows and Linux x86_64 retain the Torch/CUDA entrypoints and platform-specific setup instructions. Intel macOS is not listed as a supported target in the current uv lock. The standalone CLI and UI reject an interpreter with Torch stack packages before generation.

For nonstandard model paths, see `UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync cli --help`.

The runner installs a `sys.meta_path` import blocker rejecting `torch`, `torchvision`, `diffusers`, `transformers`, and `custom_rasterizer_kernel`, and records full package, module, `otool -L`, timing, memory, and SHA256 audit data to `report.json`.

The shareable model is `textured_mlx_torchfree.glb`. It keeps the OBJ filename and embedded PBR textures but omits the absolute path to the source OBJ. The separate `report.json` retains local paths for diagnostics. See the [cross-directory export check](mlx-productization-plan.md#portable-standalone-glb).

See the [productization measurements](mlx-productization-plan.md#step-2-evidence) for the three paired inputs and the limits of the comparison.

## Verified End-to-End Run (R7)

Measured on Apple Silicon (`mlx==0.32.4`, `Device(gpu, 0)`, Python 3.11.16, 21 installed packages, `forbidden_packages_installed=[]`, `forbidden_modules_loaded=[]`, `mesh_inpaint_processor*.so` `links_libtorch=false`) on `assets/demo.png` (`octree=256`, `shape_steps=30`, `paint_steps=15`, `render_size=1024`, `texture_size=2048`):

- **Shape stage**: load `0.20 s`, inference `61.75 s` (conditioner `0.08 s`, DiT `58.53 s`, VAE+MC `3.14 s`), MLX peak `8,208.5 MiB` → `shape_mlx_torchfree.glb` (`5,386,032` bytes, `149,588` verts / `299,180` faces, watertight).
- **Remesh / UV / 6-view Metal render**: remesh+UV `4.33 s` (`23,807` verts / `40,000` faces), 6-view render `1.76 s`.
- **Paint stage**: load `0.83 s`, inference `63.76 s` (VAE encode `3.12 s`, DINOv2-giant `0.06 s`, reference UNet `0.68 s`, 15-step UniPC `55.76 s`, chunk-2 VAE decode `4.12 s`), MLX peak `17,435.1 MiB`.
- **Bake / Inpaint / PBR GLB export**: `3.69 s` → `textured_mlx_torchfree.glb` (`1,728,440` bytes, `trimesh` PBRMaterial `baseColorTexture` + `metallicRoughnessTexture` 1024×1024).
- **Total wall time**: `137.53 s` (~2 min 18 s); process `max_rss`: `8,153.9 MiB` (`8,549,974,016` bytes, reported separately from MLX GPU peak).
- **Default backend decision**: Only Apple Silicon macOS defaults to this Torch-free MLX runtime. Torch/MPS requires `.venv-torch-runtime` and explicit `--backend torch`. Windows and Linux x86_64 keep the existing Torch/CUDA default and installation flow.
