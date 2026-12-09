# Image operations in the macOS MLX runtime

**Apple Silicon, 2026-12-09:** The explicit standalone MLX backend uses Vision for foreground selection, Accelerate for mask dilation, C++ kernels for resize, depth edges and UV repair, and Pillow for JPEG output. A fresh locked CLI/UI environment has no OpenCV distribution. The comparisons below explain why stock Core Image and vImage filters were not used for every operation.

| Current operation | macOS candidate | What the comparison established |
| --- | --- | --- |
| Select foreground on an opaque image | Vision foreground instance mask | Already the standalone default on macOS 14+. The isolated `foreground` group imported Vision without cv2, rembg, ONNX or Torch. An existing useful alpha mask is kept. |
| Read images and write texture maps | Image I/O, Core Graphics, or the existing Pillow codec | Image I/O preserved decoded PNGs, but its quality-95 JPEGs differed on the actual material maps. Pillow at quality 95 [matched all nine archived JPEGs](#native-bake-and-material-export). |
| Recenter and resize Shape input | Accelerate or standalone C++ resize | Stock vImage scaling changed pixels on all four real inputs. The [three native Shape kernels](#native-shape-input) matched OpenCV through the MLX GPU conditioner; the vDSP-only bilinear substitute did not. |
| Grow binary visibility/edge masks | Accelerate `vImageMax_Planar8` | Matched on 72 actual bake calls, including visibility and depth-edge masks, as well as synthetic masks touching borders. |
| Detect depth edges before projecting texture | Core Image `CICannyEdgeDetector` (macOS 14+) | On two synthetic 8-bit depth fixtures, default settings gave edge-mask IoU 0.447 and 0.060 versus OpenCV thresholds 30/80. With sigma 0 and thresholds divided by 255, IoU was 0.287 and 0.935. Both settings also changed which texels received paint on real meshes; see the replay below. |
| Fill remaining UV texture holes after vertex inpaint | Standalone C++ adaptation of the OpenCV 4.11 RGB radius-3 NS fill | No direct Apple SDK equivalent was identified. The [native fill](#native-uv-hole-fill) matched the six full albedo and material atlases. The earlier nearest-texel substitute did not. |

**Dependency impact.** The old arm64 OpenCV wheel was 35.6 MiB to download and its installed files totaled 97.6 MiB. The new image library built locally was 69,616 bytes on the test machine. These are installation sizes, not Git clone size or net APFS savings. BasicSR, Real-ESRGAN and facexlib still request OpenCV in the hybrid environment. Explicit rembg compatibility can also install the headless distribution.

## Standalone CLI and Gradio acceptance

We installed the locked `mlx-runtime` and `ui` groups in an empty Python 3.11.16 environment on an M5 Pro. Neither the OpenCV wheels nor the Torch stack, rembg or ONNX Runtime were present. Both generation reports recorded `Device(gpu, 0)`, the native image library and no loaded `cv2`. The library linked only Accelerate, libc++ and libSystem.

| Entry point and input | OpenCV reference | Textured GLB |
| --- | --- | --- |
| CLI, archived RGBA robot, foreground off | Previously delivered portable robot GLB | 3,032,316 bytes; SHA-256 `cb0b4324bf88a3aeea01c8573c0c4a0e324ce0285879e5261026fa6f5abb4932` |
| Queued Gradio upload, opaque coffee photograph, automatic Vision mask | Same input and settings on the unmodified previous main (`9ff72aa`) with OpenCV 4.11 | 1,495,992 bytes; SHA-256 `c7c5f6b16fd93e6312439457d5753930aeab9d061f60365f02a54a9fb668fc9e` |

Both entire GLBs matched their references byte for byte, as did each foreground PNG, Shape GLB, all 12 Paint views, the three material JPEGs and the four-view preview. Both used seed 42, 30 Shape and 15 Paint steps, octree 256, 1024 render, 2048 atlas and 40,000 remeshed faces. The older Vision coffee archive predates the Metal depth-tie fix: its foreground and Shape matched, but its Paint views did not, so we generated the OpenCV reference again on the same renderer revision. The CLI also generated a GLB from the default `assets/demo.png`; that image is different from the archived robot.

To reproduce the setup, see the [standalone guide](mlx-torch-free-runtime.md#step-2-standalone-torch-free-environment-setup). Local receipts and per-file hashes are under `~/Github/hy3d-upgrade-evidence/20261209/standalone-native-wKZkS5/`. This comparison measures output parity; it does not establish a speedup or validate CUDA, training or other exporters.

## Replay on three generated meshes

**Earlier decision: reject the Core Image / nearest-fill combination.** The two Core Image settings changed which model surfaces received paint. Replacing only the last UV repair step with a nearest-known-texel fill also changed material values on camera-visible surfaces. The coffee case alone would have understated the effect on the metallic robot.

The reference replay used each archived remeshed OBJ and its 12 original 512×512 paint views. It repeated the production bicubic upsample, six 1024×1024 views, 2048×2048 atlas, Metal rasterizer, MLX GPU bake and verified C++ vertex repair. **All nine exported JPEGs** (base color, metallic and roughness for each mesh) matched the archive byte for byte. The three reference four-view previews also matched every decoded pixel. Diffusion and foreground selection were not rerun.

| Input | Trusted texels changed: Core Image defaults / sigma 0 | Surface holes after vertex repair | Nearest fill vs NS, mean absolute error on those holes: color / metallic / roughness |
| --- | ---: | ---: | ---: |
| Robot | 60,598 / 58,714 | 805,229 | 4.54 / 3.62 / 6.11 |
| Aloe | 39,377 / 25,946 | 526,450 | 1.17 / 0.45 / 2.10 |
| Coffee | 13,328 / 7,244 | 789,886 | 1.10 / 0.36 / 0.26 |

The two comparisons isolate different causes. For the depth test, only Canny changed: the same Core Image software probe used defaults or sigma 0 with thresholds 30/255 and 80/255; both outputs were binarized at 128, and OpenCV NS still filled holes. A changed trusted texel is one accepted by only one of the two bake masks. For the fill test, OpenCV Canny stayed fixed and SciPy's Euclidean nearest-known-texel lookup replaced only NS (radius 3) after vertex repair. Known texels stayed exact. Errors use 8-bit channel levels; color averages RGB, and the two material channels are reported individually. Surface-hole counts exclude unused space outside UV triangles.

**What reached the camera:** across the robot's four fixed views, 2,093 of 346,608 foreground samples differed by more than 32 levels in metallic or roughness with nearest fill alone; the peak differences were 238 and 251, respectively. With only Canny changed, the count was 8,172 at defaults and 6,433 at sigma 0. These are sampled material values, not lit PBR renders, distinct surface texels, or a new release threshold. A boundary band in a flat atlas does not establish seam quality across mip levels.

Local reproduction evidence: `~/Github/hy3d-upgrade-evidence/20261209/native-bake-TDZEO7/` contains the frozen method, replay scripts, per-case inputs to the two operators and JSON measurements, four-view comparisons and independent review. The guard receipts are in the sibling `20261208/` directory under `native-bake-TDZEO7-*`; all GPU replays used the existing shared lock.

## Native depth-edge replay

An isolated [C++17 CPU depth-edge detector](../tools/quality_demo/native_depth_canny/depth_canny.cpp) reproduced the original masks on **18 real depth buffers** (six per mesh) and **801 synthetic cases**. Across 19,332,414 compared pixels, none differed. The scope is tightly packed single-channel uint8 depth, a 3×3 Sobel filter, L1 gradient magnitude and thresholds 30/80. The candidate library links only the system C++ and System libraries; it does not call OpenCV. Shape and Paint inference still run on the GPU.

Only Canny was substituted for the bake test. Each mesh made 12 native edge calls (six albedo, six material) and two original OpenCV NS calls. The six trust masks, six post-vertex repair inputs and hole masks, and all six final texture maps matched the reference pixels. All nine exported material JPEGs matched byte for byte and all three unlit four-view previews matched pixel for pixel. These were replays on saved model outputs, not new diffusion runs or a benchmark. That replay did not change the runtime default or dependency pins.

To run the operator-only comparison on macOS with the initialized standalone environment and Xcode tools, from the repository root:

```sh
uv run --isolated --no-project --python 3.11 --with numpy==1.24.4 --with pillow==11.3.0 --with opencv-python-headless==4.11.0.86 python tools/quality_demo/native_depth_canny/verify.py
```

Add `--archive /path/to/native-bake-TDZEO7` to include the 18 saved buffers. Without it, the verifier generates all 801 synthetic inputs locally. It compiles the candidate into a temporary directory; OpenCV is the test oracle. The full replay receipts are in `~/Github/hy3d-upgrade-evidence/20261209/canny-parity-3FTV1A/`.

## Native UV hole fill

The [isolated C++ fill](../tools/quality_demo/native_uv_inpaint/uv_inpaint.cpp) takes the RGB texture and missing-texel mask **after** the existing vertex repair. It adapts the three-channel, radius-3 `INPAINT_NS` branch of [OpenCV 4.11.0](https://github.com/opencv/opencv/blob/4.11.0/modules/photo/src/inpaint.cpp). It keeps that algorithm and its upstream notices, but links only the system C++ and System libraries. It is a CPU image operation; it does not use Vision or replace MLX inference.

On the robot, aloe and coffee, each 2048×2048 albedo and material atlas matched the archived OpenCV result in **all 75,497,472 channel values** across six maps. This includes known pixels, the holes on UV triangles, and the padding outside triangles. Each native call also ran in an isolated interpreter that could not import `cv2` or Torch. A separate verifier compares 612 synthetic cases with a live OpenCV oracle, including masks touching borders, disconnected holes, and fully known or fully masked images. The candidate accepts only packed RGB8 and a same-size uint8 mask, with width and height at least two; nonzero mask values mark holes.

In the full bake replay the previously verified native Canny stayed fixed. The renderer called it 36 times and called the candidate fill six times; the test made any call to `cv2.inpaint` fail. The trust masks and post-vertex inputs matched the references before filling. All nine exported JPEGs matched byte for byte and all three four-view previews matched pixel for pixel. Other operations, including dilation, export resize and JPEG encoding, still used OpenCV. This replay did not run diffusion, export new GLBs or test a lit, mipmapped viewer.

To verify the operator on macOS using Xcode tools and the initialized standalone environment:

```sh
uv run --isolated --no-project --python 3.11 --with numpy==1.24.4 --with pillow==11.3.0 --with opencv-python-headless==4.11.0.86 python tools/quality_demo/native_uv_inpaint/verify.py
```

Add `--archive /path/to/native-bake-TDZEO7` to compare the six saved atlases as well. The verifier uses OpenCV as its oracle. It compiles to a temporary directory and does not install the operator. Local evidence for this stage is under `~/Github/hy3d-upgrade-evidence/20261209/uv-fill-GPFGc3/`.

## Native Shape input

The [C++17 resize kernels](../tools/quality_demo/native_shape_input/resize.cpp) reproduce three operations used by the standalone Shape conditioner on this Apple Silicon build: area resize of a packed RGBA8 foreground crop, cubic resize of the white RGB8 canvas to 512×512, and float32 RGB bilinear resize to 518×518. They adapt [OpenCV 4.11.0 resize](https://github.com/opencv/opencv/blob/4.11.0/modules/imgproc/src/resize.cpp), retain its notices and link only system libraries. The standalone CLI and Gradio now use these same sources.

Four archived 8-bit foreground PNGs from three objects exercised distinct scaling and alpha cases. The original path-based loader and Pillow RGBA decode matched. The replay preserved the existing crop convention (the maximum nonzero alpha coordinate is excluded), white compositing and quantization before cubic resize.

| Archived foreground | Cropped RGBA → area output (width × height) | FP16 model input / DINO output |
| --- | --- | --- |
| Robot, existing alpha | 769×869 → 769×870 | Both byte-identical |
| Aloe, opaque control | 1023×1023 → 870×870 | Both byte-identical |
| Coffee, opaque control | 599×399 → 510×339 | Both byte-identical |
| Coffee, Vision foreground | 408×376 → 510×470 | Both byte-identical |

The saved crop, area output, composited RGB, 512 RGB, 518 float32 RGB and normalized NCHW tensors matched the production reference. A separate process blocked real imports of OpenCV and the Torch stack, decoded the same files with Pillow, ran the three kernels and evaluated the actual DINOv2-L weights on the MLX GPU. All 5,611,520 FP16 conditioning values across the four images matched; repeating the oracle was also byte-identical. This tests image-to-conditioning, not diffusion, other input formats, the Paint model, runtime speed, or a clean package install. Paint's separate DINO image preprocessing already uses Pillow.

Apple's stock vImage scaler on the same saved crops and canvases differed by up to 51/255 (area) and 59/255 (cubic). Replacing **only** the 512→518 bilinear step with the earlier vDSP implementation changed 49–168 FP16 input values per image, even though the pre-normalization peak error was only 1.19e-7. DINO output NRMSE was 0.00234–0.00323 relative to the unchanged reference. Those figures measure conditioning, not visible changes in a mesh.

To compare the native kernels with the standalone OpenCV oracle, on Apple Silicon with Xcode tools:

```sh
uv run --isolated --no-project --python 3.11 --with numpy==1.24.4 --with pillow==11.3.0 --with opencv-python-headless==4.11.0.86 python tools/quality_demo/native_shape_input/verify.py
```

The verifier compiles to a temporary directory and checks 1,260 inputs per kernel (3,780 total). Add `--archive /path/to/shape-input-u386e7` to replay the captured inputs for each operator. Local evidence: `~/Github/hy3d-upgrade-evidence/20261209/shape-input-u386e7/`, including the original mismatches, raw stage tensors, GPU conditioning comparisons and reproduction notes.

## Native bake and material export

The robot, aloe and coffee replays used their archived remeshed geometry and original paint views. Native Canny and UV fill stayed fixed; the Metal rasterizer, MLX GPU bake and existing vertex repair ran as before. We substituted the following operations in the real renderer and exporter:

| Substitution | What was compared | Result on the three meshes |
| --- | --- | --- |
| Accelerate `vImageMax_Planar8` for dilation | Binary 1024×1024 visibility and depth-edge masks, square 9×9 kernel; six views per mesh, repeated for albedo and material | All 72 invocations matched OpenCV exactly. The trust masks, repaired 2048² atlases and unlit four-view previews remained exact. |
| Native float32 linear resize | 2048² → 1024², on albedo, metallic and roughness before quantization | All nine output tensors matched byte for byte. |
| A single channel for metallic/roughness | The exporter expands each scalar to three identical RGB values. The replay checked that property, then compared selecting one channel with the original gray conversion. | All six grayscale maps matched; this does not implement arbitrary RGB-to-gray conversion. |
| Pillow JPEG | Quality 95, baseline, no optimization; RGB with 4:2:0 subsampling or single-channel grayscale | All nine files matched the archived JPEGs byte for byte with the locked Pillow build. Apple's Image I/O at quality 0.95 produced different bytes and decoded pixels on all nine (peak 7–15/255 per map). |

All three newly exported **portable GLBs** matched fresh reference exports of the archived OBJs byte for byte. The robot also matched its historical GLB exactly. The older aloe and coffee GLBs contain a source OBJ path: their binary chunks matched, and the only JSON difference was `/meshes/0/extras/file_path`. The original files were not overwritten.

A fresh Python environment containing **only NumPy and Pillow** reproduced the 72 dilation results, nine downsampled textures and nine encoded JPEGs from the saved masks/atlases without OpenCV, Torch or MLX installed. That is a CPU image-operation check. The three full bake/GLB replays used the existing MLX environment and an OpenCV oracle; they did not rerun Shape/Paint diffusion or exercise the CLI or UI in a clean install.

Run the public [verifier](../tools/quality_demo/native_bake_export/verify.py) on Apple Silicon with Xcode tools. By default it generates synthetic fixtures and compares against the installed OpenCV:

```sh
uv run --isolated --no-project --python 3.11 --with numpy==1.24.4 --with pillow==11.3.0 --with opencv-python-headless==4.11.0.86 python tools/quality_demo/native_bake_export/verify.py
```

For the saved inputs, add `--replay /path/to/bake-export-CRV6ZM --atlases /path/to/native-bake-TDZEO7`. This mode does not import OpenCV. Local evidence: `~/Github/hy3d-upgrade-evidence/20261209/bake-export-CRV6ZM/`.

The isolated replay scripts still need an OpenCV oracle for live reference comparisons; use a separate comparison environment. The standalone runtime compiles the same kernels at setup without that oracle. The measurements cover the default albedo/metallic/roughness output and the locked Pillow codec, not arbitrary normal maps or alternative encoders.

**Earlier CPU probe.** Apple Silicon, macOS 27.2.1, SDK 27.2, OpenCV 4.11.0. Inputs: `assets/demo.png`, `assets/test_inputs/aloe_plant.png`, `assets/example_images/004.png`, plus synthetic masks/depth. PNG round trips used Image I/O source/destination; both JPEG results used the same decoder; vImage/vDSP were called directly; Core Image used its software renderer with color management disabled. Results cover these fixtures, not runtime speed, oldest supported OS behavior, complete tensor parity or final GLB quality.

**Interfaces and call sites:** [Apple Image I/O](https://developer.apple.com/documentation/imageio), [Vision foreground request](https://developer.apple.com/documentation/vision/vngenerateforegroundinstancemaskrequest), [Accelerate vImage](https://developer.apple.com/documentation/accelerate/vimage), [Core Image Canny](https://developer.apple.com/documentation/coreimage/cicannyedgedetector), [OpenCV 4.11 inpainting definitions](https://github.com/opencv/opencv/blob/4.11.0/modules/photo/include/opencv2/photo.hpp). The relevant repository implementations are [Shape recentering](../hy3dshape/hy3dshape/mlx_shape_pipeline.py), [DINO preprocessing](../hy3dpaint/mlx_dinov2.py), [baking and inpaint](../hy3dpaint/DifferentiableRenderer/mlx_mesh_render.py) and [texture export](../hy3dpaint/DifferentiableRenderer/mesh_utils.py).
