# Can the macOS MLX runtime drop OpenCV?

**Apple Silicon, 2026-12-09:** A standalone foreground tool can already run without OpenCV. The full 3D runtime still needs it for model input, texture baking and export. An Apple-native port is realistic for several operations; the current evidence does not establish an equivalent for the whole pipeline.

| Current operation | macOS candidate | What the comparison established |
| --- | --- | --- |
| Select foreground on an opaque image | Vision foreground instance mask | Already the standalone default on macOS 14+. The isolated `foreground` group imported Vision without cv2, rembg, ONNX or Torch. An existing useful alpha mask is kept. |
| Read images and write texture maps | Image I/O, Core Graphics | Three PNG source → PNG round trips preserved every decoded RGBA pixel. But encoding the same opaque pixels as JPEG at nominal quality 95 gave different bytes **and** pixels: mean absolute difference 0.359–0.441 per 8-bit channel, maximum 16. The exporter writes JPEG. These are separate acceptance tests. |
| Recenter and resize Shape input | Accelerate/vImage or an explicit vDSP interpolation | The standard vImage scaling filter differs from OpenCV area and cubic. On six red-channel comparisons the mean absolute difference was 0.233–0.685 levels out of 255; single-pixel differences reached 81. A custom vDSP bilinear probe matching pixel centres, coordinate rounding and edge clamping came within **1.2e-7** of OpenCV for the DINO 512 → 518 float32 step on all three images (input range 0–1). This does not validate the other kernels. |
| Grow binary visibility/edge masks | Accelerate `vImageMax_Planar8` | Matched OpenCV dilation at every pixel for 15 cases: five binary masks including borders, empty/full and sparse masks, each at kernel sizes 3, 5 and 9. |
| Detect depth edges before projecting texture | Core Image `CICannyEdgeDetector` (macOS 14+) | On two synthetic 8-bit depth fixtures, default settings gave edge-mask IoU 0.447 and 0.060 versus OpenCV thresholds 30/80. With sigma 0 and thresholds divided by 255, IoU was 0.287 and 0.935. Both settings also changed which texels received paint on real meshes; see the replay below. |
| Fill remaining UV texture holes after vertex inpaint | Standalone C++ adaptation of the OpenCV 4.11 RGB radius-3 NS fill | No direct Apple SDK equivalent was identified. The [native fill](#native-uv-hole-fill) matched the six full albedo and material atlases. The earlier nearest-texel substitute did not. |

**Dependency impact.** The isolated macOS standalone group has one OpenCV distribution, `opencv-python-headless==4.11.0.86`. Its locked arm64 wheel is 37,326,460 bytes (35.6 MiB), and its installed files total 102,364,031 bytes (97.6 MiB) on the test machine. Neither number is Git clone size, and the latter is not net APFS space reclaimed. The hybrid environment also has third-party requirements: BasicSR, Real-ESRGAN and facexlib request `opencv-python`, and rembg requests the headless distribution. Deleting a project pin does not remove those dependencies.

## Replay on three generated meshes

**Keep OpenCV in the standalone macOS MLX install.** The two Core Image settings changed which model surfaces received paint. Replacing only the last UV repair step with a nearest-known-texel fill also changed material values on camera-visible surfaces. The coffee case alone would have understated the effect on the metallic robot.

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

Only Canny was substituted for the bake test. Each mesh made 12 native edge calls (six albedo, six material) and two original OpenCV NS calls. The six trust masks, six post-vertex repair inputs and hole masks, and all six final texture maps matched the reference pixels. All nine exported material JPEGs matched byte for byte and all three unlit four-view previews matched pixel for pixel. These were replays on saved model outputs, not new diffusion runs or a benchmark. The runtime default and dependency pins are unchanged.

To run the operator-only comparison on macOS with the initialized standalone environment and Xcode tools, from the repository root:

```sh
uv run --no-project --python .venv-mlx-runtime/bin/python python tools/quality_demo/native_depth_canny/verify.py
```

Add `--archive /path/to/native-bake-TDZEO7` to include the 18 saved buffers. Without it, the verifier generates all 801 synthetic inputs locally. It compiles the candidate into a temporary directory; OpenCV is the test oracle. The full replay receipts are in `~/Github/hy3d-upgrade-evidence/20261209/canny-parity-3FTV1A/`.

## Native UV hole fill

The [isolated C++ fill](../tools/quality_demo/native_uv_inpaint/uv_inpaint.cpp) takes the RGB texture and missing-texel mask **after** the existing vertex repair. It adapts the three-channel, radius-3 `INPAINT_NS` branch of [OpenCV 4.11.0](https://github.com/opencv/opencv/blob/4.11.0/modules/photo/src/inpaint.cpp). It keeps that algorithm and its upstream notices, but links only the system C++ and System libraries. It is a CPU image operation; it does not use Vision or replace MLX inference.

On the robot, aloe and coffee, each 2048×2048 albedo and material atlas matched the archived OpenCV result in **all 75,497,472 channel values** across six maps. This includes known pixels, the holes on UV triangles, and the padding outside triangles. Each native call also ran in an isolated interpreter that could not import `cv2` or Torch. A separate verifier compares 612 synthetic cases with a live OpenCV oracle, including masks touching borders, disconnected holes, and fully known or fully masked images. The candidate accepts only packed RGB8 and a same-size uint8 mask, with width and height at least two; nonzero mask values mark holes.

In the full bake replay the previously verified native Canny stayed fixed. The renderer called it 36 times and called the candidate fill six times; the test made any call to `cv2.inpaint` fail. The trust masks and post-vertex inputs matched the references before filling. All nine exported JPEGs matched byte for byte and all three four-view previews matched pixel for pixel. Other operations, including dilation, export resize and JPEG encoding, still used OpenCV. This replay did not run diffusion, export new GLBs or test a lit, mipmapped viewer.

To verify the operator on macOS using Xcode tools and the initialized standalone environment:

```sh
uv run --no-project --python .venv-mlx-runtime/bin/python python tools/quality_demo/native_uv_inpaint/verify.py
```

Add `--archive /path/to/native-bake-TDZEO7` to compare the six saved atlases as well. The verifier uses OpenCV as its oracle. It compiles to a temporary directory and does not install the operator. Local evidence for this stage is under `~/Github/hy3d-upgrade-evidence/20261209/uv-fill-GPFGc3/`.

**Remaining before removing the wheel:** compare Shape's area/cubic resize and the DINO input against their saved tensors, then verify bake dilation, export downsampling, color conversion and JPEG encoding in the runtime. Both native bake operators are validation tools only. Removing the wheel still requires an isolated install without `cv2` and accepted GLBs from both CLI and Gradio.

**Earlier CPU probe.** Apple Silicon, macOS 27.2.1, SDK 27.2, OpenCV 4.11.0. Inputs: `assets/demo.png`, `assets/test_inputs/aloe_plant.png`, `assets/example_images/004.png`, plus synthetic masks/depth. PNG round trips used Image I/O source/destination; both JPEG results used the same decoder; vImage/vDSP were called directly; Core Image used its software renderer with color management disabled. Results cover these fixtures, not runtime speed, oldest supported OS behavior, complete tensor parity or final GLB quality.

**Interfaces and call sites:** [Apple Image I/O](https://developer.apple.com/documentation/imageio), [Vision foreground request](https://developer.apple.com/documentation/vision/vngenerateforegroundinstancemaskrequest), [Accelerate vImage](https://developer.apple.com/documentation/accelerate/vimage), [Core Image Canny](https://developer.apple.com/documentation/coreimage/cicannyedgedetector), [OpenCV 4.11 inpainting definitions](https://github.com/opencv/opencv/blob/4.11.0/modules/photo/include/opencv2/photo.hpp). The relevant repository implementations are [Shape recentering](../hy3dshape/hy3dshape/mlx_shape_pipeline.py), [DINO preprocessing](../hy3dpaint/mlx_dinov2.py), [baking and inpaint](../hy3dpaint/DifferentiableRenderer/mlx_mesh_render.py) and [texture export](../hy3dpaint/DifferentiableRenderer/mesh_utils.py).
