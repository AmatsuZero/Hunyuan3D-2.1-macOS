
# Hunyuan3D-2.1-macOS

> **Fork of [Tencent/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) optimized for Apple Silicon.**
> Apple Silicon macOS selects standalone MLX when no backend is specified. Windows and Linux x86_64 retain their Torch/CUDA pipeline defaults. macOS also supports the Torch/MPS runtime through explicit `--backend torch`.
>
> Tencent is not affiliated with, associated with, sponsoring, or endorsing this fork.

## Fast clone for inference

For a first run, fetch the code, the default CLI image and one Gradio gallery example. This leaves the other gallery PNGs on GitHub until requested; uploading your own image works the same way.

```bash
git clone --depth 1 --single-branch --branch main --no-tags --filter=blob:none --no-checkout https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS.git
cd Hunyuan3D-2.1-macOS
git sparse-checkout set --no-cone '/*' '!/assets/example_images/*' '/assets/example_images/004.png'
git checkout main
```

To fetch the full gallery later, run `git sparse-checkout disable`. If you want all 108 examples from the start, use `git clone --depth 1 --single-branch --branch main --no-tags https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS.git`. A full-history clone also transfers the old training-sample blobs. Model weights and training samples are separate downloads.

## Choose a macOS backend

This table covers Apple Silicon macOS. Windows and Linux x86_64 retain the Torch/CUDA pipeline defaults and their platform-specific setup instructions.

| Backend | When to use it | How to run it |
| --- | --- | --- |
| Standalone MLX (Apple Silicon macOS default) | Generate a shape and textured PBR GLB from one image without Torch in the inference environment. | Set up `.venv` with the [MLX runtime guide](docs/mlx-torch-free-runtime.md), then run `cli` or `app`. |
| Torch/MPS hybrid (explicit on macOS) | Use the existing Torch pipeline and its automatic MLX acceleration. | Set up `.venv-torch-runtime` with the [macOS installation guide](#install-requirements-macos----apple-silicon), then pass `--backend torch`. |

Run commands from the repository root. On Apple Silicon, initialize the default MLX runtime once. Add `--with-ui` when you want Gradio:

```bash
uv run --no-project --python 3.11.16 tools/setup_mlx_runtime.py --with-ui
UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync cli --image assets/demo.png --output-dir outputs/first-run
UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync app
```

On the standalone MLX CLI, opt in to the Quality policy to lower Paint memory use while retaining the same generation settings:

```bash
UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync cli --image assets/demo.png \
  --output-dir outputs/quality-run --execution-policy quality
```

Omit the flag or pass `--execution-policy default` to use the default policy. The [Quality validation report](docs/macos-quality-validation.md) includes the measured memory, latency, and output comparisons.

To reduce peak memory with the same generation settings, use `--execution-policy low-memory`. Shape loads the image encoder, DiT and VAE in sequence, releasing each after its stage. The DiT evaluates one routed expert at a time to reduce peak memory. This added 5–15% to Shape time in [three paired runs](docs/macos-capacity.md#routed-experts-in-low-memory). Paint loads DINOv2, the reference UNet and the inner UNet one at a time. It retains the projected features and attention cache, loads the inner UNet once for all denoising steps, then releases it before VAE decoding. Reusing a pipeline reloads the staged models for each generation, which can add I/O time. Use `--execution-policy quality` to keep each pipeline’s models resident.

For a finer Shape grid and larger textures, use `--execution-policy ultra`. Ultra uses Quality's memory settings and raises the octree resolution from 256 to 384. Paint generates six 512 × 512 views per map and bakes a 4096 × 4096 atlas. Export halves each dimension, so the GLB contains 2048 × 2048 textures (1024 × 1024 with Quality). The larger grid and atlas can cost extra time and memory. Override either setting with `--octree-resolution` or `--texture-size`, or switch back to `--execution-policy quality` for both standard sizes.

For an untextured GLB, use `--execution-policy shape-only` or its alias `--no-texture`. This mode uses the full pipeline's Shape settings and writes `shape_mlx_torchfree.glb`, `foreground.png` and `report.json` in a fresh directory.

If you have only the three Shape bundles, run `uv run --no-project --python 3.11.16 tools/setup_mlx_runtime.py --skip-model-check` for the initial installation. The CLI checks all three bundles in `artifacts/mlx-bundles/shape` at launch. Use `--shape-bundles-dir` to specify another location.

```bash
UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync cli --image assets/demo.png \
  --output-dir outputs/shape-run --execution-policy shape-only
```

The first explicit `--backend torch` request creates `.venv-torch-runtime` automatically. You can preinstall it with Gradio before launching the UI:

```bash
uv run --no-project --python 3.11.16 tools/setup_torch_runtime.py --with-ui
```

Run Torch/MPS in that environment:

```bash
UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync cli --backend torch \
  --image assets/demo.png --output-dir outputs/first-run
UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync app --backend torch
```

The setup commands choose disjoint dependency groups and prepare each runtime's native extensions. `UV_PROJECT_ENVIRONMENT` selects the environment for that command. `--no-sync` prevents uv from adding project default groups at launch. Use a fresh output directory for each CLI run. The UI listens on `http://127.0.0.1:8080`.

In standalone mode, Shape and Paint neural inference run on the Apple GPU via MLX/Metal. Mesh remeshing and UV unwrapping run on the CPU.

On macOS, the default MLX CLI or Gradio install needs neither OpenCV nor Torch. Vision handles foreground extraction; native resize, depth edges, mask dilation and UV repair handle the image operations used by Shape and Paint. Pillow writes the material JPEGs. See the [image operation and output comparisons](docs/macos-native-image-operations.md). The optional Torch/MPS and ONNX foreground runtimes retain their own dependencies.

On an M5 Pro (48 GB), the standalone runtime took **154–178 s** on three inputs; pure Torch/MPS took **318–319 s** on the same inputs with background removal off. All six runs exported PBR textures. After a [Shape export fix](docs/mlx-productization-plan.md#standalone-shape-export), all three standalone Shape meshes passed the watertightness check. The aloe leaf contours still differ between backends. See the [paired measurements and quality observations](docs/mlx-productization-plan.md#step-2-evidence).

Standalone Metal resolves overlapping faces at equal depth [consistently](docs/mlx-productization-plan.md#standalone-metal-depth-ties). The standalone textured GLB omits the local source OBJ path. Exporting the same robot mesh and textures to two different directories produced [byte-identical GLBs](docs/mlx-productization-plan.md#portable-standalone-glb).

## Optional training data

The CLI and Gradio demos do not need the eight Shape training examples. To install them for [DiT training](hy3dshape/README.md#data-preprocessing), run the locked asset-tools group from the repository root:

```bash
uv run --isolated --locked --only-group asset-tools tools/fetch_mini_trainset.py
```

The helper downloads only the training samples from Tencent’s pinned Hugging Face **Space**, verifies their contents, and leaves any existing modified dataset untouched.

**Model weights** are in Tencent’s Hugging Face **model repository** of the same name. Downloaded and converted weights live in the in-project, git-ignored `artifacts/` directory at the repository root (override with `HUNYUAN3D_ARTIFACTS_ROOT`). To fetch the original model snapshot for conversion, from the repository root:

```bash
uv run --isolated --locked --only-group asset-tools huggingface-cli download \
  tencent/Hunyuan3D-2.1 --revision 0b94677654c57bb9a6b6845cd7b704ccf551d327 \
  --local-dir "${HUNYUAN3D_ARTIFACTS_ROOT:-./artifacts}/Hunyuan3D-2.1-modelscope"
```

The [standalone MLX guide](docs/mlx-torch-free-runtime.md) explains how to convert those weights or reuse existing MLX bundles.

## HTTP API

The HTTP API uses the Torch worker. On Apple Silicon, install the API group in `.venv-torch-runtime` and start the server with MPS for Shape. Paint selects its device automatically.

```bash
uv run --no-project --python 3.11.16 tools/setup_torch_runtime.py --with-api
mkdir -p gradio_cache
UV_PROJECT_ENVIRONMENT=.venv-torch-runtime uv run --no-sync python api_server.py --host 127.0.0.1 --port 8081 --device mps
```

On NVIDIA GPUs, activate your CUDA environment with the model and API dependencies installed and run:

```bash
mkdir -p gradio_cache
python api_server.py --host 127.0.0.1 --port 8081 --device cuda
```

The interactive API documentation is available at `http://localhost:8081/docs`; [API_DOCUMENTATION.md](API_DOCUMENTATION.md) describes the endpoints, and `python examples/api_client.py` is a manual HTTP client.

## Quality tools

After installing the Torch runtime, inspect the Torch quality tools with uv. Some defaults point to local evaluation files; check the paths before running a generation.

```bash
UV_PROJECT_ENVIRONMENT=.venv-torch-runtime uv run --no-sync python tools/quality_demo/run_shape_quality.py --help
UV_PROJECT_ENVIRONMENT=.venv-torch-runtime uv run --no-sync python tools/quality_demo/run_paint.py --help
UV_PROJECT_ENVIRONMENT=.venv-torch-runtime uv run --no-sync python tools/quality_demo/audit_mps.py --help
```

## Hybrid texture paint benchmarks (M4 Max, 128 GB)

These earlier measurements cover the paint stage of the hybrid pipeline; they exclude shape generation.

| Metric | Upstream MPS | This Fork (hybrid MLX) | Speedup |
|--------|-------------|-----------------|---------|
| Total paint time (6 views, 40K faces) | ~387s (6.5 min) | **184s (3.1 min)** | **2.1x** |
| Diffusion only (15 steps) | ~330s | **~112s** | **2.9x** |
| Per-step (inner UNet) | ~22s | **~6.4s** | **3.4x** |

MLX's fused SDPA Metal kernel is **5.1x faster** than PyTorch MPS SDPA at production dimensions (fp16, multi-head attention at 320-1280 channels). The remaining gap to 5.1x is the non-attention parts of the UNet (convolutions, norms, residuals) where MLX and MPS are roughly equal.

### Stage Breakdown

| Stage | Time | Device |
|-------|------|--------|
| Remesh + UV | ~5.5s | CPU |
| View selection + render | ~1.3s | Metal GPU |
| Diffusion (15 steps) | ~1.9 min | MLX Metal GPU |
| Super-resolution | ~11s | MPS GPU |
| Bake + inpaint | ~12s | Metal GPU + CPU |
| **Total** | **~3.1 min** | |

### How It Works

The paint pipeline's inner UNet (1.09B params, `UNet2DConditionModel` with custom `Basic2p5DTransformerBlock`) is ported to Apple MLX. A dispatch wrapper runs step 1 in PyTorch (to populate the outer UNet's caches) and steps 2-15 in MLX. The MLX backend activates automatically on Apple Silicon when MLX is installed; if unavailable, it falls back to PyTorch MPS with `torch.compile(backend="aot_eager")` optimizations.

## Modified / Added Files

All upstream files are unchanged unless listed here. Per Section 3.b of the [Tencent Hunyuan 3D 2.1 Community License Agreement](LICENSE), modified files carry prominent notices.

### Modified from upstream

| File | Changes |
|------|---------|
| `hy3dshape/hy3dshape/pipelines.py` | Added `_setup_mlx()` — auto-wires MLX DiT + VAE decoder on non-CUDA devices |
| `hy3dpaint/textureGenPipeline.py` | Added `_setup_mlx_inference()`, `_optimize_for_unified_memory()`, `release_models()`, `num_inference_steps` override |
| `hy3dpaint/custom_rasterizer/setup.py` | macOS build flags (no CUDA), CPU-only kernel |
| `hy3dpaint/DifferentiableRenderer/compile_mesh_painter.sh` | macOS compiler detection |

### Added in this fork

| File | Purpose |
|------|---------|
| `hy3dshape/hy3dshape/mlx_dit.py` | MLX implementation of HunYuanDiTPlain (shape denoising transformer) |
| `hy3dshape/hy3dshape/mlx_dit_utils.py` | DiT dispatch wrapper + on-the-fly weight conversion from PyTorch |
| `hy3dshape/hy3dshape/mlx_vae_decoder.py` | MLX implementation of CrossAttentionDecoder (shape VAE) |
| `hy3dshape/hy3dshape/mlx_vae_decoder_utils.py` | VAE decoder dispatch wrapper + weight conversion |
| `hy3dpaint/mlx_unet.py` | MLX implementation of the inner UNet (5 custom attention mechanisms) |
| `hy3dpaint/mlx_utils.py` | `MLXDispatchUNet` wrapper + weight loading from PyTorch checkpoint |
| `hy3dpaint/test_quality_parity.py` | End-to-end quality parity test (MLX vs PyTorch MPS) |
| `hy3dpaint/utils/device_utils.py` | Unified device detection (CUDA/MPS/CPU) |
| `notebooks/colab_cuda_test.ipynb` | Colab notebook verifying CUDA still works with fork changes |
| `NOTICE` | Required license notice per Section 3.d |

See [macOS installation](#install-requirements-macos----apple-silicon) for the explicit Torch runtime setup, or the [MLX guide](docs/mlx-torch-free-runtime.md) for the macOS default.

---

*Below is the original upstream README.*

---

<p align="center">
  <img src="https://raw.githubusercontent.com/Tencent-Hunyuan/Hunyuan3D-2.1/82920d643c0dc2f7bfd7255f45f62d386edfe60c/assets/images/teaser.jpg">
</p>


<div align="center">
  <a href=https://3d.hunyuan.tencent.com target="_blank"><img src=https://img.shields.io/badge/Official%20Site-333399.svg?logo=homepage height=22px></a>
  <a href=https://huggingface.co/spaces/tencent/Hunyuan3D-2.1  target="_blank"><img src=https://img.shields.io/badge/%F0%9F%A4%97%20Demo-276cb4.svg height=22px></a>
  <a href=https://huggingface.co/tencent/Hunyuan3D-2.1 target="_blank"><img src=https://img.shields.io/badge/%F0%9F%A4%97%20Models-d96902.svg height=22px></a>
  <a href=https://3d-models.hunyuan.tencent.com/ target="_blank"><img src= https://img.shields.io/badge/Page-bb8a2e.svg?logo=github height=22px></a>
  <a href=https://discord.gg/dNBrdrGGMa target="_blank"><img src= https://img.shields.io/badge/Discord-white.svg?logo=discord height=22px></a>
  <a href=https://arxiv.org/pdf/2506.15442 target="_blank"><img src=https://img.shields.io/badge/Report-b5212f.svg?logo=arxiv height=22px></a>
  <a href=https://x.com/TencentHunyuan target="_blank"><img src=https://img.shields.io/badge/Hunyuan-black.svg?logo=x height=22px></a>
 <a href="#community-resources" target="_blank"><img src=https://img.shields.io/badge/Community-lavender.svg?logo=homeassistantcommunitystore height=22px></a>
</div>

[//]: # (  <a href=# target="_blank"><img src=https://img.shields.io/badge/Report-b5212f.svg?logo=arxiv height=22px></a>)

[//]: # (  <a href=# target="_blank"><img src= https://img.shields.io/badge/Colab-8f2628.svg?logo=googlecolab height=22px></a>)

[//]: # (  <a href="#"><img alt="PyPI - Downloads" src="https://img.shields.io/pypi/v/mulankit?logo=pypi"  height=22px></a>)
<br>

## 🔥 News

- Jul 26, 2025: 🤗 We release the first open-source, simulation-capable, immersive 3D world generation model, [HunyuanWorld-1.0](https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0)!
- Jun 19, 2025: 👋 We present the [technical report](https://arxiv.org/pdf/2506.15442) of Hunyuan3D-2.1, please check out the details and spark some discussion!
- Jun 13, 2025: 🤗 We release the first production-ready 3D asset generation model, Hunyuan3D-2.1!

> Join our **[Wechat](#)** and **[Discord](https://discord.gg/dNBrdrGGMa)** group to discuss and find help from us.

| Wechat Group                                     | Xiaohongshu                                           | X                                           | Discord                                           |
|--------------------------------------------------|-------------------------------------------------------|---------------------------------------------|---------------------------------------------------|
| <img src="assets/qrcode/wechat.png"  height=140> | <img src="assets/qrcode/xiaohongshu.png"  height=140> | <img src="assets/qrcode/x.png"  height=140> | <img src="assets/qrcode/discord.png"  height=140> |

## 🤗 Community Contribution Leaderboard
1. By [@visualbruno](https://github.com/visualbruno)
  - ComfyUI-Hunyuan3d-2-1: https://github.com/visualbruno/ComfyUI-Hunyuan3d-2-1
2. By [@VR-Jobs](https://github.com/VR-Jobs)
  - Hunyuan3d-2-1 Unity Support: https://github.com/VR-Jobs/Hunyuan3D-2.1-Unity-XR-PC-Phone

## ☯️ **Hunyuan3D 2.1**

### Architecture

Tencent Hunyuan3D-2.1 is a scalable 3D asset creation system that advances state-of-the-art 3D generation through two pivotal innovations: Fully Open-Source Framework and  Physically-Based Rendering (PBR) Texture Synthesis. For the first time, the system releases full model weights and training code, enabling community developers to directly fine-tune and extend the model for diverse downstream applications. This transparency accelerates academic research and industrial deployment. Moreover, replacing the prior RGB-based texture model, the upgraded PBR pipeline leverages  physics-grounded material simulation  to generate textures with photorealistic light interaction (e.g., metallic reflections, subsurface scattering).

<p align="left">
  <img src="https://raw.githubusercontent.com/Tencent-Hunyuan/Hunyuan3D-2.1/82920d643c0dc2f7bfd7255f45f62d386edfe60c/assets/images/pipeline.png">
</p>

### Performance

We have evaluated Hunyuan3D 2.1 with other open-source as well as close-source 3d-generation methods.
The numerical results indicate that Hunyuan3D 2.1 surpasses all baselines in the quality of generated textured 3D assets
and the condition following ability.

| Model                   | ULIP-T(⬆)   | ULIP-I(⬆) | Uni3D-T(⬆)      | Uni3D-I(⬆) |
|-------------------------|-----------|-------------|-------------|---------------|
| Michelangelo  | 0.0752     | 0.1152      | 0.2133     | 0.2611         |
| Craftsman | 0.0745     | 0.1296      | 0.2375     | 0.2987         |
| TripoSG | 0.0767     | 0.1225      | 0.2506     | 0.3129       |
| Step1X-3D | 0.0735     | 0.1183      | 0.2554     | 0.3195         |
| Trellis | 0.0769     | 0.1267      | 0.2496     | 0.3116         |
| Direct3D-S2 | 0.0706     | 0.1134      | 0.2346     | 0.2930         |
| Hunyuan3D-Shape-2.1           | **0.0774** | **0.1395**  | **0.2556** | **0.3213** |


| Model                   | CLIP-FiD(⬇)   | CMMD(⬇) | CLIP-I(⬆)      | LPIPS(⬇) |
|-------------------------|-----------|-------------|-------------|---------------|
| SyncMVD-IPA  | 28.39     | 2.397      | 0.8823     | 0.1423         |
| TexGen | 28.24     | 2.448      | 0.8818     | 0.1331         |
| Hunyuan3D-2.0 | 26.44     | 2.318     | 0.8893     | 0.1261         |
| Hunyuan3D-Paint-2.1           | **24.78** | **2.191**  | **0.9207** | **0.1211**     |



## 🎁 Models Zoo

It takes 10 GB VRAM for shape generation, 21GB for texture generation and 29GB for shape and texture generation in total.


| Model                      | Description                 | Date       | Size | Huggingface                                                                               |
|----------------------------|-----------------------------|------------|------|-------------------------------------------------------------------------------------------|
| Hunyuan3D-Shape-v2-1         | Image to Shape Model        | 2025-06-14 | 3.3B | [Download](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/main/hunyuan3d-dit-v2-1)         |
| Hunyuan3D-Paint-v2-1       | Texture Generation Model    | 2025-06-14 | 2B | [Download](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/main/hunyuan3d-paintpbr-v2-1)       |


## 🤗 Get Started with Hunyuan3D 2.1

Hunyuan3D 2.1 supports Macos, Windows, Linux. You may follow the next steps to use Hunyuan3D 2.1 via:

### Install Requirements (Linux / Windows -- CUDA)
We test our model with Python 3.10 and PyTorch 2.5.1+cu124.
```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements/cuda.txt

cd hy3dpaint/custom_rasterizer
pip install -e .
cd ../..
cd hy3dpaint/DifferentiableRenderer
bash compile_mesh_painter.sh
cd ../..

wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -P ckpt
```

`requirements/cuda.txt` is the CUDA pip manifest; root `requirements.txt` includes it for compatibility. The commands above apply to CUDA, including its native extensions.

### Install Requirements (macOS -- Apple Silicon)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Xcode for the native builds. The root `pyproject.toml`, `.python-version` and `uv.lock` define the macOS Python 3.11 environment. The `requirements/macos-*.txt` files record earlier validation environments; `hy3dshape/requirements.txt` remains an upstream pip compatibility list.

| Root uv group | What it installs |
| --- | --- |
| `shape` / `paint` | Torch dependencies for geometry / texturing. For one component use `uv sync --locked --no-default-groups --group shape` or substitute `paint` in a fresh environment. |
| `torch` (uv static default group) | Both components for hybrid inference. Apple Silicon macOS setup selects `mlx-runtime` explicitly for its default environment. |
| `api` / `ui` | The FastAPI web stack / Gradio including that web stack. `uv sync --locked --only-group api` installs just the HTTP dependencies, without a model worker. |
| `mlx-runtime` | The independent Apple Silicon runtime. The setup script selects this group, checks the weights, and builds its native extension. |

Use the explicit Torch setup command to install hybrid dependencies and native extensions into `.venv-torch-runtime`:

```bash
uv run --no-project --python 3.11.16 tools/setup_torch_runtime.py --with-ui

mkdir -p ckpt
curl -fL -o ckpt/RealESRGAN_x4plus.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

Rerun the setup command after changing locked dependencies. It reinstalls the editable rasterizer and verifies the shared mesh inpaint extension. See [the backend commands](#choose-a-macos-backend) to launch either runtime.

On macOS 14+, standalone MLX uses Apple Vision for opaque images and keeps an existing alpha matte. A fresh standalone install needs neither ONNX Runtime nor a segmentation-model download. The shared `foreground` uv group selects rembg/ONNX on Windows x64; Windows 3D generation still uses the CUDA instructions. See the [standalone runtime guide](docs/mlx-torch-free-runtime.md) for conversion, optional ONNX compatibility and environment overrides. Migration history and session handoffs are indexed in [docs/handoffs/](docs/handoffs/README.md).

### Code Usage

We designed a diffusers-like API to use our shape generation model - Hunyuan3D-Shape and texture synthesis model -
Hunyuan3D-Paint.

```python
import sys
sys.path.insert(0, './hy3dshape')
sys.path.insert(0, './hy3dpaint')
from textureGenPipeline import Hunyuan3DPaintPipeline
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

# let's generate a mesh first
shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2.1')
mesh_untextured = shape_pipeline(image='assets/demo.png')[0]

paint_pipeline = Hunyuan3DPaintPipeline(Hunyuan3DPaintConfig(max_num_view=6, resolution=512))
mesh_textured = paint_pipeline(mesh_path, image_path='assets/demo.png')
```


### Gradio App

For the macOS Torch/MPS UI, install the optional UI group and pass Gradio options after `app`:

```bash
uv run --no-project --python 3.11.16 tools/setup_torch_runtime.py --with-ui
UV_PROJECT_ENVIRONMENT=.venv-torch-runtime uv run --no-sync app --backend torch --low_vram_mode
```


## 🔗 BibTeX

If you found this repository helpful, please cite our reports:

```bibtex
@misc{hunyuan3d2025hunyuan3d,
    title={Hunyuan3D 2.1: From Images to High-Fidelity 3D Assets with Production-Ready PBR Material},
    author={Tencent Hunyuan3D Team},
    year={2025},
    eprint={2506.15442},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
}

@misc{hunyuan3d22025tencent,
    title={Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation},
    author={Tencent Hunyuan3D Team},
    year={2025},
    eprint={2501.12202},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
}

@misc{yang2024hunyuan3d,
    title={Hunyuan3D 1.0: A Unified Framework for Text-to-3D and Image-to-3D Generation},
    author={Tencent Hunyuan3D Team},
    year={2024},
    eprint={2411.02293},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
}
```

## Acknowledgements

We would like to thank the contributors to
the [TripoSG](https://github.com/VAST-AI-Research/TripoSG), [Trellis](https://github.com/microsoft/TRELLIS),  [DINOv2](https://github.com/facebookresearch/dinov2), [Stable Diffusion](https://github.com/Stability-AI/stablediffusion), [FLUX](https://github.com/black-forest-labs/flux), [diffusers](https://github.com/huggingface/diffusers), [HuggingFace](https://huggingface.co), [CraftsMan3D](https://github.com/wyysf-98/CraftsMan3D), [Michelangelo](https://github.com/NeuralCarver/Michelangelo/tree/main), [Hunyuan-DiT](https://github.com/Tencent-Hunyuan/HunyuanDiT), and [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo) repositories, for their open research and
exploration.

## Star History

<a href="https://star-history.com/#Tencent-Hunyuan/Hunyuan3D-2.1&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Tencent-Hunyuan/Hunyuan3D-2.1&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Tencent-Hunyuan/Hunyuan3D-2.1&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Tencent-Hunyuan/Hunyuan3D-2.1&type=Date" />
 </picture>
</a>
