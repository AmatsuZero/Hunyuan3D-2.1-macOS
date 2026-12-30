# Paint Engine 构建与证据收口（2026-12-31）

## 本轮结果

状态为 **PartiallyVerified**。

- `Hunyuan3DKit/fixtures` Python 单元测试通过，6/6。
- `Hunyuan3DKit/fixtures` Python `compileall` 通过。
- 当前 Swift 源文件逐文件 `swiftc -parse` 通过。
- 主仓 launcher 回归测试通过，26/26。
- 证据与日志已上传到 Google Drive，上传包只包含报告、JSON、日志和校验清单。

上传后又完成了一轮本地重跑，结果仍与上述边界一致。

- Paint fixture 回归通过。
- Paint condition 回归通过。
- 主仓 launcher 回归通过，26/26。
- Swift 全源码逐文件 parse 通过。
- 可重建的 `.build` 缓存已清理，避免把临时产物当作交付内容。

本轮更新后的证据归档已上传到 Google Drive，归档只包含证据与日志。归档 SHA-256 为 `3408b0ec31f1d5cf7003868c3a85634a7b4b3c772dbdfb901ab4192f45c5ae87`。

随后补充了 simulator 资源边界的 fail-fast 处理。`loadRasterizer` 现在在 iOS Simulator 上返回明确的 physical-device 限制错误，不再拼接不存在的 `rasterizer-.metallib` 路径。Swift parse、Paint fixtures 和 launcher 回归在该改动后再次通过。最新证据归档 SHA-256 为 `da17a4e0ed708ddcdd4e655d1c7d0ca8a24f64159cd2fd0e6082af59bf95a422`。

另外，已绕过 SwiftPM/MLX 链接层，直接对 4 个 TextureProcessing 源文件和 1 个 NativeGeometry 源文件做目标级 C/C++ 编译。`arm64-apple-macos14.0` 与 `arm64-apple-ios17.0` 各 5 个对象文件均通过。该结果只证明原生源文件和 SDK 目标编译通过，不替代 SwiftPM、MLX 或 Metal 链接验收。

两个目标的静态归档也已生成并记录 SHA-256，分别为 macOS `2023fabb9f7e898df1fe31ad95fe72d952278342fcab2179192af657784d3dad` 与 iPhoneOS `7fa89875bf0974097f92db9378dcd855ef667c0abdc78bcc6b6facf0e286678a`。

为后续恢复环境后的重建收口，新增 `Hunyuan3DKit/fixtures/build_blockparity_local.sh`。它使用本机缓存的 MLX 依赖，在临时 path-dependency manifest 中显式传入 macOS 或 iPhoneOS SDK 与 target，不修改宿主 Package.swift。脚本语法通过，两个目标都已实测进入对应 Metal 编译命令。当前失败仍是 MetalToolchain 缺失。

本轮尝试把结果写回 GitHub Issue #8 时，读取权限正常，但评论写入仍返回 `403 Resource not accessible by integration`。没有声称 GitHub 同步成功，原始回执保存在 `github-sync.json`。

## 当前阻塞

状态为 **Blocked（环境）**。

在可写临时目录注册本地 mlx-swift / swift-numerics 依赖后，SwiftPM 已进入 MLX C++/Metal 构建阶段，但 Xcode 27.3 的 `metal` 工具仍报：

```text
error: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain
```

再次执行 `xcodebuild -downloadComponent MetalToolchain` 时，Apple MobileAsset catalog 获取失败。完整 `BlockParity` 编译因此没有新的 Verified 结果。

随后复用了本机缓存的 `mlx-swift 0.33.1` 与 `swift-numerics 1.1.1`，通过临时 path-dependency manifest 重新构建。SwiftPM 成功进入 434 项构建计划，并开始编译 MLX 生成的 Metal 源文件，随后因缺少 MetalToolchain 在 `scaled_dot_product_attention.metal`、`steel_attention.metal`、`rope.metal` 等文件处失败。该回执排除了网络依赖抓取和源码路径问题，原始输出见 `swift-localdeps-blockparity-rerun.log`。

本轮继续推进时，新增了只读交付预检脚本 `experiments/apple-mobile-runtime/preflight/check_hunyuan3dkit_delivery.py`。它检查 Package.swift 的 macOS 14、iOS 17、visionOS 1 声明、5 个 MSL 源文件、生成的 `default.metallib` 和 Git 追踪状态。给定 `.app` 时还会检查 `MinimumOSVersion`、`vtool -show-build`、`otool -l` 与 `otool -L`，不会改写 Mach-O 的 `minos` 或启动链接。当前预检结果为 `PartiallyVerified` 的环境边界，未生成 `default.metallib` 因而不能放行完整交付。

同一源码状态下重新运行了 Python fixture 单元测试 6/6、主仓 launcher 回归 26/26、Python `compileall`、Swift 全源码 `swiftc -parse` 和构建脚本 `bash -n`。原始回执集中在 `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/`。

另外新增 `Hunyuan3DKit/fixtures/build_native_targets_local.sh`，用不含 MLX 依赖的临时 SwiftPM manifest 单独构建共享原生 target。`TextureProcessing` 的 4 个源文件和 `NativeGeometry` 的 1 个源文件在 `arm64-apple-macos14.0` 与 `arm64-apple-ios17.0` 均通过 SwiftPM 构建，并生成两套静态归档。该结果验证了跨平台原生层的 SwiftPM 集成，范围不包含 MLX 或 Metal 链接。原始日志和 SHA-256 见 `native-targets-build-20261231.json`。

还记录了一次 `--triple arm64-apple-ios17.0` 的尝试。SwiftPM 在当前配置中仍生成了 `air64-apple-macos14.0` 的 MLX Metal 命令，因此该日志只能作为构建环境诊断，不能算作 iPhoneOS 编译或真机验收。

本轮再次执行下载命令，仍失败于：

```text
xcodebuild: error: Failed fetching catalog for assetType (com.apple.MobileAsset.MetalToolchain), serverParameters ({
    RequestedBuild = 27C47;
})
```

直接运行 Paint metallib 构建脚本也确认 `metallib` 工具当前不可用。原始输出见 `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/metaltoolchain-download-rerun-20261231.log` 和 `metaltoolchain-current-rerun.log`。

直接从当前 worktree 执行 `swift build` 还受到本机 Clang module cache 权限限制。该问题与源码诊断分开记录，未通过修改系统路径或 hack `minos` 绕过。

主仓 `test_mlx_paint_vae` 也没有在本轮宣称通过，因为测试进程报告 `mlx::load_device` 在当前沙箱中没有可用 Metal device。launcher 回归测试不依赖 GPU，26/26 通过。

## 证据边界

- 已验证的 6 个 Python fixture 测试只证明 fixture 校验逻辑，不证明 Swift MLX 运行时已编译或端到端 Paint 已通过。
- 既有 Robot/Aloe USB 回放归档仍保留并已有 Drive 回执，但它们对应之前的签包/构建，不能替代当前源码移入后的新 Swift 编译与 replay。
- 当前未修改 `artifacts`，未把任何生成的 `.metallib` 加入 Git，未修改 macOS 默认 Python/MLX 入口。

## 下一门槛

1. MetalToolchain 可用后，重新构建当前 `Hunyuan3DKit` 的 `BlockParity`。
2. 生成 macOS 与 iphoneos 两份 AOT `default.metallib`，分别保存 SHA256。
3. 使用新 UUID 的 Aloe fixture 完成 macOS replay，再部署到 iPhone 16 Pro Max 完成 USB replay。
4. 只有新构建、macOS replay 和真机 replay 都有原始回执后，才把本阶段标为 Verified 并创建 PR。
