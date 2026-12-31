# Paint Engine 构建与证据收口（2026-12-31）

## 本轮结果

状态为 **PartiallyVerifiedWithSigningBlocked**。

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

本轮继续推进时，新增了只读交付预检脚本 `experiments/apple-mobile-runtime/preflight/check_hunyuan3dkit_delivery.py`。它检查 Package.swift 的 macOS 14、iOS 17 声明、5 个 MSL 源文件、生成的 `default.metallib` 和 Git 追踪状态。给定 `.app` 时还会检查 `MinimumOSVersion`、`vtool -show-build`、`otool -l` 与 `otool -L`，不会改写 Mach-O 的 `minos` 或启动链接。当前预检结果为 `PartiallyVerified` 的环境边界，未生成 `default.metallib` 因而不能放行完整交付。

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

## New verified build path

The previous MetalToolchain blocker was isolated to SwiftPM's generated `metal` command. A bounded workaround now exists for local builds. `MLX_SWIFT_METAL_MODE=resource` excludes MLX generated `.metal` files from the C target, compiles them once with the mounted Apple MetalToolchain cryptex, embeds the generated `default.metallib` as a resource, and then links the Swift/C++ targets normally.

**Verified** on 2026-12-31:

- `BlockParity` built for `arm64-apple-macos14.0`.
- `BlockParity` built for `arm64-apple-ios17.0`.
- The iPhoneOS binary reports `LC_BUILD_VERSION minos 17.0 sdk 17.0`.
- Generated binaries and `default.metallib` files stayed in `/tmp` and are not Git-tracked.
- SHA-256 and raw build logs are in `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/blockparity-resource-*`.

The macOS binary cannot execute MLX in this sandbox because it reports `No Metal device available`. This is a runtime environment blocker after successful target compilation and AOT generation. The current-source iPhone replay still needs a stable CoreDevice connection and complete Documents recovery.

The experimental `MemoryProbe` host now exposes a `Generate Paint GLB` button that calls `runPaintValidation(.engine)` with the same foreground and running-state gate as Shape. The source parses successfully. A fresh Xcode project build remains blocked before compilation because SwiftPM tries to write diagnostics under the sandbox-protected user cache.


## Resource bundle diagnosis and fix

The first current personal-signed Paint launch reached `render_start` and returned `missingRasterizer`. Package inspection showed that the app contained `mlx-swift_Cmlx.bundle/default.metallib` and `Hunyuan3DKit_Hunyuan3DKit.bundle/Resources/rasterizer-ios.metallib`, but did not contain `Hunyuan3DKit_Hunyuan3DKit.bundle/default.metallib`. `loadPaintKernelLibrary()` requests the Hunyuan3DKit resource bundle, so the MLX bundle copy cannot satisfy that lookup.

**Verified** using the already signed v4 personal artifact. It contains `Hunyuan3DKit_Hunyuan3DKit.bundle/default.metallib` with SHA-256 `b37cb4869be64099748ba66c91be07cc905bf8375e76d88640f3862f6c68d4c7`. After installation on iPhone 16 Pro Max, the preserved device replay reached `paint_success` and produced `paint.glb`, `albedo.rgb8`, `material.rgb8`, `coverage.u8`, and `trajectory.safetensors`. The replay took 1081.68 seconds, with a sampled XNU footprint peak of 2654.38 MiB and MLX peak of 2341.55 MiB. Raw receipt, telemetry and output hashes are in `experiments/apple-mobile-runtime/evidence/paint-engine-ios-20261231-resource-fix/`.

The source now accepts both bundle-root and `Resources/default.metallib` layouts. `experiments/apple-mobile-runtime/memory-probe/build_paint_app.sh` makes the external AOT injection explicit before signing. The fresh current-source unsigned Xcode rebuild is now **Verified** after correcting temporary project paths. The v4 device replay remains a resource-layout verification because the current host has no valid signing identity for a new current-source package.

## Fresh current-source Xcode build rerun

在补齐临时副本的 `tools/quality_demo` 并修正临时 `MemoryProbe.xcodeproj` 的相对路径后，重新执行了带本地 `Hunyuan3DKit`、`mlx-swift` 和 `swift-numerics` 依赖的 Xcode 构建。该构建使用 iOS 17.0、`MemoryProbeIncreased`、`CODE_SIGNING_ALLOWED=NO`，原始日志为 `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/memoryprobe-current-source-localdeps-build-rerun5-20261231.log`，结果为 `BUILD SUCCEEDED [48.717 sec]`。

产物静态核验结果如下。

- `MinimumOSVersion` 为 `17.0`。
- `LC_BUILD_VERSION` 为 iOS `minos 17.0`、`sdk 27.3`。
- `mlx-swift_Cmlx.bundle/default.metallib` 存在。
- 外部注入的 `Hunyuan3DKit_Hunyuan3DKit.bundle/default.metallib` 存在，SHA-256 为 `b37cb4869be64099748ba66c91be07cc905bf8375e76d88640f3862f6c68d4c7`。
- 生成的 `.app` 和 `.metallib` 均保留在 `/private/tmp`，没有进入 Git 追踪。

原始收口回执为 `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/current-source-rerun5/receipt.json`。本次仍未冒充真机验收。当前主机 `security find-identity -v -p codesigning` 返回 `0 valid identities found`，因此当前源码的新包无法在本轮重新签名，iPhone 16 Pro Max 的新源码 replay 继续标记为 Blocked。此前 v4 签包的 Paint 成功回放仍只证明资源布局修复，不能替代本次当前源码签名回放。

## 构建脚本收口

代码审查后补充了三项可重复性保护。

- `build_blockparity_local.sh` 现在会在生成临时 manifest 后断言 `swift-numerics` 已改为本地 path dependency。
- resource mode 在展平 MLX Metal 文件前检查 duplicate basename，并只把一个标记文件作为 SwiftPM resource，避免把 Metal 源文本带入 bundle。
- `build_paint_app.sh` 新增 `CLONED_SOURCE_PACKAGES_DIR_PATH` 与 `DISABLE_AUTOMATIC_PACKAGE_RESOLUTION=1` 可选开关，允许调用方固定本地 package checkout。

修改后 resource-mode SwiftPM 编译已进入并完成 `BlockParity-product` 构建。该次脚本回归在外部 metallib 工具路径变化处停止，原始日志为 `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/swift-localdeps-blockparity-resource-macos-rerun2-20261231.log`，不影响已完成的 rerun5 iOS unsigned Xcode build 结论。

## Build script hardening rerun

在 2026-12-31 的收口回归中，`build_blockparity_local.sh` 增加了 MetalToolchain 早期可执行性检查，继续保留本地 `swift-numerics` 重写断言、Metal basename 冲突检查和 resource mode 的 source 排除。`build_paint_metallib.sh` 增加了 `METAL_TOOL`、`METALLIB_TOOL` 覆盖路径的可执行性检查，并将缺失工具报告为可执行的安装或路径修复动作。

**Verified**：bash 语法检查通过，6 个 Paint fixture unittest 通过，delivery preflight 通过，且未生成或追踪新的 `.metallib`。原始回执为 `experiments/apple-mobile-runtime/evidence/paint-engine-port-20261231-build/current/build-script-hardening-20261231.json`。

**Blocked**：本机 `metal --version` 仍报告 `missing Metal Toolchain`，`xcrun --find metallib` 无法解析工具，`xcodebuild -downloadComponent MetalToolchain` 仍因 `Failed fetching catalog for assetType com.apple.MobileAsset.MetalToolchain` 失败。新的脚本会在进入 SwiftPM 编译前明确停止，不再产生长串误导性的 Metal 编译错误。

## Current MetalToolchain gate rerun

状态为 **Verified** for the bounded resource-mode build gate。

The mounted Xcode 27.3 MetalToolchain cryptex was executable at
`/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.3.47.0.qCWPXo/Metal.xctoolchain/usr/bin`。
Using its absolute `metal` and `metallib` paths, the five Paint MSL sources compiled and linked for both `air64-apple-macos14.0` and `air64-apple-ios17.0`。

- AOT metallib evidence: `experiments/apple-mobile-runtime/evidence/paint-metaltoolchain-gate-B7DB1A16-BADC-42A2-A8DF-1E27D5F45661/`
- macOS metallib SHA-256: `c73fed6ba16f8f1c4c5f3377b63e2e6cdf3a64f0b423c50ce1777bfce5dfef31`
- iPhoneOS metallib SHA-256: `4d8ae8c5046e27d248e4a706fbc4021a42cd317a682d9ddbd224553aa175b4fe`
- Metal version: `32023.928 (metalfe-32023.928.1)`

The local resource-mode `BlockParity` gate then completed for both targets with exit code 0, using the pinned local `mlx-swift` and `swift-numerics` checkouts. Binary hashes and raw logs are preserved in
`experiments/apple-mobile-runtime/evidence/paint-blockparity-gate-E0E2EFF2-6163-49B9-B473-E5F751082097/`。

- macOS BlockParity SHA-256: `fe776345e75a8f9e06448466acec94e506896b26b4e0624966ad451c9f34fa76`
- iPhoneOS BlockParity SHA-256: `60b5ea19fb0284626b671b734c82661d42c6eb97a145438931431dfdfcf635dd`

This closes the AOT and target compilation gate. It does not change the current-source iPhone replay boundary: signing identity and CoreDeviceService remain separate device gates.

## Current-source device replay update (2026-12-31)

- **Verified**：current-source checkout `f2e5951` was personally signed, installed and replayed on iPhone 16 Pro Max under run `C9BA57BD-9D3B-48BA-9E02-AC0FC892D324`. The receipt is `status=success` / `reason=completed`, with 23,023 telemetry samples.
- **Verified**：GLB structure, ordered geometry, ordered UV, embedded PBR pixels and coverage IoU `0.9999990920411506` passed.
- **Verified**：peak XNU footprint `2615.83 MiB`, peak MLX `2341.55 MiB`, minimum available memory `3527.86 MiB`, released MLX cache `0`.
- **Verified**：strict q8 cross-host trajectory remains failed (`max NRMSE 0.0381421511`, `min cosine 0.9992724624`, final latent NRMSE `0.0173470242`). q8 remains opt-in only.
- **Hypothesis**：the historical dense baseline root cause remains unresolved; the current dense GPU first strict mismatch is `guided_11`.
- **Documented**：full raw recovery and comparison evidence is recorded in `docs/research/apple-mobile-runtime/40-paint-engine-current-source-device-replay-20261231.md`.
