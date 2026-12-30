# Paint 真机严格 parity 诊断（2026-12-31）

状态：**Verified / Hypothesis**。本页把 2026-12-30 双样本输出与历史 Python Quality capture、历史 v22 签包证据做交叉核对，区分已经验证的差异和下一步待验证的构建原因。

## 已验证差异

对 Robot 和 Aloe 的新 UUID 输出执行：

```sh
python Hunyuan3DKit/fixtures/paint_engine.py compare \
  <python-quality-capture> <fixture> <iphone-output> --require-trajectory
```

| 样本 | 成品结构 | 条件逐位相同 | 首个轨迹失败 | 超限项 | 末步 latent NRMSE | 末步 cosine |
|---|---|---:|---|---:|---:|---:|
| Robot | 通过 | 9/27 | `guided_3` | 42/75 | 0.023826 | 0.999716 |
| Aloe | 通过 | 9/27 | `guided_10` | 8/75 | 0.008467 | 0.999964 |

共同精确的 9 个条件为四组 RoPE 正弦余弦和 `paint_text`。Robot/Aloe 的 `model_input`、`paint_dino` 以及多组几何条件发生变化。历史 Python capture 与历史 Swift 条件文件逐位一致，因此当前差异在进入 Inner UNet 之前已经存在。

原始比较文件：

- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-robot/python-quality-compare.json`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-aloe/python-quality-compare.json`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-robot/condition-diff.json`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-aloe/condition-diff.json`

## 历史精确构建对照

历史 v22 真机签包的构建回执记录了：

- `build = 22`
- `minOS = 17.0`
- `sdk = iphoneos27.3`
- 构建命令显式传入 `MTL_FAST_MATH=NO`
- `binary SHA-256 = 1de340b383495ab5889aae4134ef6cbc24c5ae4205478fe2c595aba89e8fe9dbc`
- Robot/Aloe `phone-audit.json` 均为 `exact_tensors = 100`，`differing_tensors = []`

证据位于 `hy3d-upgrade-evidence/20261229/paint-adaptive.lRkWHzO1/down2-trace.TfHB5MGB/`，包括 `ios-build.log`、`verified.json` 和 `phone-audit.json`。

当前 `experiments/apple-mobile-runtime/memory-probe/MemoryProbe.xcodeproj/project.pbxproj` 的 Debug、Baseline、Increased 配置都声明 `MTL_FAST_MATH = YES`。这只是当前工程默认值的 **Verified** 事实。当前 2026-12-30 双样本没有保存对应的 App binary SHA、Xcode build command 或 metallib SHA，因此不能仅凭输出差异确认它们是否使用了相同的精确构建。

## 结论与下一步

- **Verified**：当前双样本的严格 Python parity 未通过，但成品结构、内存释放和 PBR 导出通过。
- **Verified**：历史 v22 的 `MTL_FAST_MATH=NO` 签包曾在同一 iPhone 16 Pro Max 上达到逐项精确 block parity。
- **Hypothesis**：当前双样本的首要风险是签包构建 provenance 漂移，优先检查 `MTL_FAST_MATH`、mlx-swift `default.metallib` 和 Hunyuan3DKit `default.metallib` 的 SHA-256，再与 v22 复现。
- **下一步**：用当前主干源码重新生成 Increased 签包，显式传入 `MTL_FAST_MATH=NO`，保存 binary/metallib/build-command receipt，再用同一 Robot/Aloe fixture 重跑。若 parity 恢复，收敛为构建门禁修复。若仍失败，再进入 `ConditionRaster`、DINO 和 `model_input` 的算子级定位。

## 2026-12-31 复现尝试与证据归档

已保存本轮实际命令和完整日志：

- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-provenance/build-receipt.json`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-provenance/xcodebuild-fastmath-no.log`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-provenance/xcodebuild-initial.log`

本轮命令确实传入了 `MTL_FAST_MATH=NO`，但没有进入源码编译。当前 Codex shell 的 `127.0.0.1:7897` 代理端口不可连接，Xcode 无法解析锁定的 `mlx-swift 0.33.1` 和 `swift-numerics 1.1.1`，因此该构建状态标记为 **Blocked**，不能据此判断 fast-math 是否修复 parity。

Robot/Aloe 原始证据和本报告已上传到 Google Drive。Drive 单文件限制为 100 MiB，归档被分成 3 个分片并附 SHA-256 manifest。完整上传 receipt 位于 `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-drive-upload.json`。归档完整 SHA-256 为 `82d7d0e2990777c271ec5664684e813098d2c5cbd6376ca467ce924074888336`。

## 进一步归因（同日复核）

历史 `paint-metal-math` 实验提供了反证，不能把 `MTL_FAST_MATH` 当作唯一根因。该实验在同一 M5 Pro 上使用同一源码和 mlx-swift revision 对比 macOS precise/fast 两种 Metal 数学模式。Robot 两种模式对 Python 都未通过，Aloe 两种模式都通过，同时历史 iPhone Robot latent 仍与 macOS fast 有差异。也就是说，fast-math 需要固定为构建门禁，但它不能单独解释本轮双样本的条件差异。

当前 `condition-diff.json` 给出更具体的定位边界。四组 `sin/cos` 和 `paint_text` 逐位一致，`model_input`、`paint_dino` 以及多组 `down_*` / `up_*` 发生差异。对源码历史版本的 diff 显示，当前 Paint 代码在这轮之后新增或替换了以下路径：

- `PaintViewRenderer` 的 conditioning 缩放改为 Double 除法后转 Float，并切换到 `condition_` Metal kernel 前缀。
- `PaintDINOCondition` 引入显式 fused dense+bias、分组 FP16 转换和 q8 bundle 分支。
- `PaintConditionTensors` 将旋转频率生成移到 Metal kernel，但本轮四组旋转张量仍逐位一致。

因此下一轮应按以下顺序做同一 fixture 的小范围回放。先锁定 `PaintGeometry.render` 输出的 normals/positions，再锁定 DINO backbone hidden 与 projector 输出，最后才重放 Inner UNet。若 `paint_dino` 已在进入 UNet 前偏离，优先收敛 DINO 输入预处理、backbone 数学模式和权重加载路径，不继续盲目修改 denoiser。

另一个重要事实是，历史 v23 精确真机签包的 5 个关键 Swift 文件与当前 `Hunyuan3D-2.1-macOS` 工作树逐个 SHA-256 相同，包含 `PaintConditionTensors.swift`、`PaintDINOCondition.swift`、`PaintViewRenderer.swift`、`PaintEngine.swift` 和 `PaintGeometry.swift`。因此当前差异更像是构建配置、Metal 产物或运行时环境漂移，而不是这些 Swift 源文件在 v23 之后被改坏。这个事实提高了 `MTL_FAST_MATH` 与两个 `default.metallib` provenance 检查的优先级，但仍需同一源码重建并在真机复测才能定案。

## 2026-12-31 精确构建复现

状态：**Verified build / Verified Robot replay / Aloe replay pending**。

已使用 macOS 主工作树中的 Paint-capable `MemoryProbeIncreased` 工程，复用仓库内 pinned 的 `mlx-swift 0.33.1` / `swift-numerics 1.1.1` 快照，显式传入 `MTL_FAST_MATH=NO`，完成 iPhoneOS 27.3、iOS 17.0 的个人开发签名构建。构建和签名原始日志位于：

- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-provenance/xcodebuild-paintprobe-fastmath-no-signed.log`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-provenance/paintprobe-signed-build-receipt.json`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-provenance/paintprobe-fastmath-no-artifact-receipt.json`

该成品的可核对事实如下：

- App 二进制 SHA-256 为 `0281b7b8000294affbee3a4fe6aa71ca9420dcabfefa76ea88f1039c9586863e`。
- `Info.plist` 的 `MinimumOSVersion` 为 `17.0`，`DTSDKName` 为 `iphoneos27.3`。
- `xcrun vtool -show-build` 的 `LC_BUILD_VERSION` 为 `minos 17.0`、`sdk 27.3`。
- `mlx-swift_Cmlx.bundle/default.metallib` SHA-256 为 `34acf28976468aab11688f672c22001e94331645a5b84060ee68e1ff1ce497ba`。
- `Hunyuan3DKit_Hunyuan3DKit.bundle/default.metallib` SHA-256 为 `0a0e375f4c6dbfca00c583b8bae9007dc723f8d805360e09a519a843b6c3912d`。
- 宿主 `otool -L` 未出现 MLX 组件的 `LC_LOAD_DYLIB` 或 `LC_LOAD_WEAK_DYLIB`。MLX 以内嵌 SwiftPM 资源 bundle 形式存在。
- 个人签名 entitlement 包含 `com.apple.developer.kernel.increased-memory-limit=true`。

使用该成品在同一台 iPhone 16 Pro Max 上创建了新 UUID 的 Robot replay：

- UUID `31BED6B6-CC5F-448D-96A0-587201FB9CAF`
- 本地证据目录 `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-fastmath-no-robot-31BED6B6-CC5F-448D-96A0-587201FB9CAF/`
- 设备已有的八个 Paint 模型资产目录保持只读复用，仍为 `Documents/paint-assets-BC960B81-1560-4824-A6A7-235C6CEC8087`。

该 replay 已完成，原始回执、遥测、输出 SHA-256 和 Python trajectory comparison 均已回读。结构导出通过，Robot 的 15 步轨迹仍未通过严格门槛。Fast-Math-NO 构建本身没有恢复完整 parity，因此不能作为单独修复合入。

### Fast-Math-NO Robot 回读

**Verified**：`python-quality-compare.json` 的结果为：

- GLB 结构、顶点顺序、UV、内嵌 albedo 和 metallic/roughness 全部通过。
- 条件张量逐位相同为 `9/27`，仍只有四组 RoPE `sin/cos` 和 `paint_text` 相同。
- 15 步轨迹首个超限仍发生在 `guided_3`，末步 latent `NRMSE=0.023826`、`cosine=0.999716`。
- 轨迹汇总的最大 NRMSE 为 `0.054033`，最小 cosine 为 `0.998540`。
- 设备回收后 footprint 为 `387.034 MiB`，MLX cache 为 `0`，无 memory warning。该内存结论来自同一 UUID 的原始 `summary.json` 和 `telemetry.jsonl`。

原始对照文件：

- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-fastmath-no-robot-31BED6B6-CC5F-448D-96A0-587201FB9CAF/python-quality-compare.json`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-drive-upload-fastmath-robot.json`

归档已拆成两个小于 100 MiB 的 Drive 分片并完成上传。分片的 Drive ID、SHA-256 和重组命令保存在上传回执中。原始 247 MiB 目录仍保留在本地，待下一轮需要重放时再删除，避免在 Aloe 复测前丢失可直接回读的设备原件。

### 当前边界

- **Verified**：`MTL_FAST_MATH=NO` 的签名构建在 iPhone 16 Pro Max 上可运行，低内存回收表现稳定。
- **Verified**：构建选项没有消除进入 Inner UNet 之前的 `model_input`、`paint_dino` 和 geometry condition 差异。
- **Hypothesis**：下一步优先级仍是 `PaintGeometry.render` 的 normals/positions、DINO backbone hidden 和 projector 输出。仅继续调整 fast-math 或 denoiser 不能解释当前边界。
- **Blocked**：同一签名包的 Aloe replay 尚未完成。本机当前 `xcrun devicectl` 无法连接 CoreDeviceService，未伪造 Aloe 结果。
- **Blocked**：GitHub connector 读取了 issue #8，但写入评论返回 `403 Resource not accessible by integration`。本轮同步请求和错误原文保存在 `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-github-sync.json`，因此 Milestone 8 尚未声称已完成线上回写。
- **Blocked**：尝试在当前 shell 对同一 Robot fixture 做 macOS `BlockParity` 回放时，SwiftPM 被沙箱拒绝（`sandbox-exec: sandbox_apply: Operation not permitted`）。原始日志和回执保存在 `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-provenance/macos-blockparity-replay-build.log` 与同名 JSON，未把该次尝试计入 macOS parity。

## 2026-12-31 条件差异排序

状态：**Verified**。对两份已保存的 `condition-diff.json` 做了只读归并，原始输入 SHA-256 和归并结果保存在 `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-condition-divergence-ranked.json`。归并脚本为 `experiments/apple-mobile-runtime/diagnose_condition_divergence.py`。

- 两个样本都逐位一致的条件仍为 9 个，包括四组 RoPE 正余弦和 `paint_text`。
- 按流水线顺序，最早的非精确条件是 `model_input`，随后是 `paint_dino`。这两个条件都发生在 Inner UNet 的 `down_*` / `up_*` 输出之前。
- `up_2_0_0` 的数值 NRMSE 最大，但它是下游放大结果，不能作为首个根因定位点。
- 因此下一次复放的最小顺序固定为 `PaintGeometry.render` 的 positions/normals、DINO backbone hidden、DINO projector 输出，最后才检查 Inner UNet 首个 guided branch。

## 2026-12-31 源码 provenance 审计

状态：**Verified**。将历史 v23 精确构建快照与当前 macOS `Hunyuan3DKit/Sources` 的关键文件逐个计算 SHA-256，原始结果保存在 `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-source-provenance-audit.json`。

- `PaintGeometry.swift`、`PaintDINOCondition.swift`、`PaintViewRenderer.swift`、`PaintConditionTensors.swift`、`PaintEngine.swift` 五个输入/条件文件逐字节一致。
- 当前运行时相对 v23 有变化的文件集中在 `Blocks.swift`、`PaintInnerUNet.swift`、`PaintUNet.swift`、`PaintDenoisingFixture.swift` 和 `BlockParity/main.swift`。
- 这些变化主要包括 trace 保留/移除、阶段缓存和重复运行控制。它们不改变 `PaintGeometry` 或 DINO 源码，因此下一轮不应先改几何或 DINO 算法。应先构建一个只恢复 v23 trace/评估边界的对照包，验证 MLX lazy graph / Metal kernel 调度是否是 `model_input` 之后差异的触发因素。

## 2026-12-31 macOS Geometry 构建与回放

状态：**Verified**。在主工作树 `Hunyuan3D-2.1-macOS/Hunyuan3DKit` 使用 Xcode 27.3 和 pinned `mlx-swift 0.33.1` 完成 `BlockParity` macOS arm64 构建，随后对保存的 Aloe fixture 执行 `--paint-geometry`。原始构建日志在 `/private/tmp/hy3d-paint-blockparity-build.log`，回放证据在 `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261231-macos-geometry-aloe/`。

- `xcodebuild` 构建成功，产物为 `/private/tmp/hy3d-paint-blockparity-build/Build/Products/Debug/BlockParity`。
- Geometry-only 回放生成 9 个条件张量和 13-view RGB，MLX peak 为 131,923,968 bytes，XNU `phys_footprint` 峰值为 265.74 MiB。
- 当前 macOS 产物与历史 Aloe 条件文件中的 RoPE 张量形状一致，但存在约 `7.6e-06` 以内的浮点差异。该结果只能说明 macOS 几何路径可独立构建和回放，不能把微小 RoPE 差异当作 iPhone parity 根因。
- 下一次 macOS 回放应在同一构建中增加 `model_input` 和 DINO hidden/projector 的保存点，再与两份原始 iPhone 条件文件逐阶段比较。

## 2026-12-31 临时 macOS 中间张量探针

状态：**Blocked（环境） / Hypothesis unchanged**。为保存 `geometry_normals_rgb8`、`geometry_positions_rgb8`、`paint_dino_pixels`、`paint_dino_hidden` 和 `paint_dino_projected`，创建了只读临时副本 `/private/tmp/hy3d-paint-stage-probe-src`，并修复了副本内失效的 `Resources/rasterizer.metal` 相对软链。源码副本未写回主仓。

离线依赖已核对为 `mlx-swift 0.33.1`，revision `4838dd67987ffb10bfa75005cdf5f8766171d3e8`。SwiftPM 解析和本地 checkout 复用已成功进入 MLX Metal 编译阶段，但当前 Xcode 27.3 缺少 Metal Toolchain。直接调用 `metal` 的原始错误为：

```text
error: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain
```

因此本次没有生成新的中间张量，也没有把 Aloe macOS Paint replay 标记为 Verified。原始日志已上传 Drive，见 `paint-stage-probe-local-build.log`。下一次可执行动作是安装 Apple MetalToolchain 后，复用同一临时副本和本地依赖重新构建，不需要改动模型或主运行时。

MetalToolchain 下载尝试也已实测。`xcodebuild -downloadComponent MetalToolchain` 在 2026-12-31 02:45 CST 开始下载，但无法获取 `com.apple.MobileAsset.MetalToolchain` catalog，原始错误为 `Failed fetching catalog ... RequestedBuild 27C47`。`metal` 仍不可执行。该结果标记为 **Blocked（Apple MobileAsset catalog/network）**，不是代码编译失败。
