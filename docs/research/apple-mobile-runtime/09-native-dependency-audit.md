# 09 · Native Dependency 移植审计

## 1. 原生 C/C++/Metal 源码体积与 iOS 17 arm64 交叉编译验证

全部现有原生算子合计仅 **2,137 行**，且 **零 libtorch、零 OpenCV 依赖**【Verified】：

| 文件 | 行数 | macOS `otool -L` | `arm64-apple-ios17.0` 交叉编译实测 | 产物大小 |
|---|---:|---|---|---:|
| `tools/quality_demo/native_shape_input/resize.cpp` | 850 | `libc++`, `libSystem` | **✅ 通过（0 错误）** | 23 KB (`resize_ios.o`) |
| `tools/quality_demo/native_depth_canny/depth_canny.cpp` | 246 | `libc++`, `libSystem` | **✅ 通过（0 错误）** | 7.5 KB (`depth_canny_ios.o`) |
| `tools/quality_demo/native_uv_inpaint/uv_inpaint.cpp` | 368 | `libc++`, `libSystem` | **✅ 通过（0 错误）** | 9.8 KB (`uv_inpaint_ios.o`) |
| `tools/quality_demo/native_bake_export/mask_dilate.c` | 7 | `Accelerate` | **✅ 通过（0 错误）** | 632 B (`mask_dilate_ios.o`) |
| `hy3dpaint/DifferentiableRenderer/mesh_inpaint_processor.cpp` | 395 | `libc++`, `libSystem` | 待剥离 `pybind11` 壳（核心 ~360 行纯 C++） | — |
| `hy3dpaint/custom_rasterizer/custom_rasterizer/rasterizer.metal` | 271 | MSL (32-bit atomic) | **Blocked**：本机缺 `MetalToolchain` 组件（需 `xcodebuild -downloadComponent MetalToolchain`） | — |

## 2. 全部依赖处置表

| 依赖 | 处置策略 | 移动端技术方案 | 风险 |
|---|---|---|---|
| `NumPy` / `SciPy` | 移除 / 替代 | `MLXArray` + `Accelerate (vDSP/vImage)` + `simd` | 低 |
| `PyBind11` / `PyObjC` | 无需移植 | Swift 原生调用 + Swift/C++ Interop 或纯 C ABI | 低 |
| Apple `Vision` | **直接复用** | `import Vision` (`VNGenerateForegroundInstanceMaskRequest`, iOS 17+) | 低 |
| `rasterizer.metal` | **直接复用** | Swift Metal + AOT 预编译 `.metallib` | 低 |
| 4 个图像 C/C++ 算子 | **直接复用** | SwiftPM C++ Target（已实测通过 iOS 17 arm64 编译） | 低 |
| `mesh_inpaint_processor.cpp` | **剥离绑定后复用** | 删除 `pybind11` 包装，暴露纯 C 函数指针接口 | 低 |
| `skimage.measure.marching_cubes` | **重新实现 / 替代** | C++ Lewiner Marching Cubes（须验证拓扑水密性） | **中** |
| `pymeshlab` (QEC 减面) | **第三方 C++ 库替代** | **`meshoptimizer`** (`meshopt_simplify`, MIT, 零依赖) 或 FQMS | **中** |
| `xatlas` | **直接重编译为 iOS** | 仅 `xatlas.h/.cpp` 两文件，零依赖，SwiftPM C++ Target | 低 |
| `trimesh` GLB Export | **替代** | `tinygltf` / `cgltf` 或手工 glTF 2.0 二进制打包（控制 PBR 与便携性） | 低-中 |
| `Pillow` (JPEG q95) | **Apple 原生替代** | `ImageIO` / `CGImageDestination` | 低 |
| `safetensors` | **直接复用** | `mlx-swift` `MLX.loadArrays(url:)` | 低 |
| `convert_mlx_*.py` + Torch 栈 | **保留为离线开发工具** | 在 macOS 预处理为移动端 bundle（含 FP16/q8/lean Ref UNet） | 无 |
| `Model I/O` / `RealityKit` | 按需集成 | USDZ/GLB 导出与端侧实时 PBR 预览 | 无 |

## 3. 打包与互操作建议

- **Swift Package Manager**：`Hunyuan3DKit` 当前声明 `.macOS(.v14)` 和 `.iOS(.v17)`。visionOS 仍保留为后续适配方向，当前不作为已实现平台交付。
- **Swift / C++ Interop**：推荐以 **纯 C 头文件 ABI** 暴露 `CHy3DImageOps` 与 `CHy3DGeometry`，兼容性与编译速度均优于复杂 C++ 模板直接互操作。
- **Metal Library Packaging**：通过 Xcode / `metal` CLI 将 `rasterizer.metal` 预编译为 `.metallib` 并放入 Bundle 资源，避免 iOS 运行时源码编译延迟。
- **XCFramework**：仅在需要分发闭源二进制 SDK 给第三方 iOS App 时封装，内部开发阶段直接用 SPM 源码 Target 即可。
