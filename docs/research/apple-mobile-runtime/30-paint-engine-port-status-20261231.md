# Paint Engine 共享核心移植状态（2026-12-31）

## 范围

本阶段将 macOS 工作树中已完成的 Paint Engine Swift 实现移入独立移动 Runtime PoC 的 `Hunyuan3DKit`，目标是让后续 iOS/iPadOS 宿主复用同一套 Paint 核心。没有修改 macOS 主仓默认 Python/MLX 入口，也没有复制或修改模型权重。

## 已完成

状态为 **Verified（源码与静态边界）**。

- 移入 Paint geometry、VAE encoder/decoder、DINOv2-Giant condition、Reference UNet cache、Inner UNet、UniPC scheduler、texture baker、PBR GLB exporter 和对应 BlockFixture 入口。
- 复用现有 `ModelWeights`、NativeGeometry、TextureProcessing 和 Shape Only 目标。
- 保留 Shape Only 的公开入口，同时把 Paint 的 Metal kernel 加载与 Shape rasterizer 加载分开。
- 新增 `Hunyuan3DKit/fixtures/build_paint_metallib.sh`。脚本从仓库内 MSL 生成平台 AOT `default.metallib`，生成文件由 `.gitignore` 排除。
- `Package.swift` 声明 macOS 14 和 iOS 17，资源目录继续使用 SwiftPM bundle。visionOS 暂不列为已实现平台，因为当前 rasterizer 构建脚本与运行时没有 xros 资源路径。

## 验证证据

- `swift package dump-package` 通过，使用临时可写 Clang module cache。
- `fixtures` Python 文件 `compileall` 通过。
- `build_paint_metallib.sh` `bash -n` 通过。
- `git diff --check` 通过。

## 当前阻塞

状态为 **Blocked（环境）**。

完整 Swift 编译、AOT Metal 编译、macOS Paint replay、iPhone/iPad Paint replay 尚未在本阶段重新宣称 Verified。Xcode 27.3 当前缺少 MetalToolchain，`xcodebuild -downloadComponent MetalToolchain` 又因无法获取 `com.apple.MobileAsset.MetalToolchain` catalog 失败。源码移植因此已收口到可构建边界，但生成 `default.metallib` 和运行时验收必须等待 MetalToolchain 可用。

## 下一步

1. 在 MetalToolchain 可用后分别生成 macOS 和 iphoneos `default.metallib`。
2. 用固定 Aloe fixture 运行 `BlockParity --paint-engine`，回读条件张量、15 步轨迹、GLB、纹理和 footprint。
3. 再把同一 fixture 部署到 iPhone 16 Pro Max，完成 USB 端 Paint replay。设备目前可发现，但 DeviceKit agent 启动仍超时。
4. 只有 macOS 和真机证据都达到既定门槛后，才提交这一批共享 Paint 核心和宿主接入改动。
