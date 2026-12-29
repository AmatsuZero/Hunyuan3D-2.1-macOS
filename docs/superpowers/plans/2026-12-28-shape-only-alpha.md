# Hunyuan3DKit Shape Only Alpha Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将已通过单次真机验证的 Swift Shape 路径交付为可重复验收的 iPhone 16 Pro Max 内部 Alpha。

**Architecture:** Bundle v2 负责权重完整性和布局校验，Hunyuan3DKit 保持共享生成核心，MemoryProbe 承担前台运行、取消和遥测。macOS `BlockParity` 使用同一核心和 Python MLX 数值参考。

**Tech Stack:** Swift 6、mlx-swift 0.33.1、C++17、已有 C ABI 图像算子及同源 AOT Metal、macOS 14 / iOS 17 构建目标。

**Spec:** [Apple Runtime · macOS Quality 与 Shape Only Alpha](../specs/2026-12-28-apple-runtime-production-design.md)

## Global Constraints

- Alpha 仅接收本地预分割 RGBA 和本地 Shape bundle，一次一个前台请求。验收参数固定 15 步、32 格、seed 42。
- Shape 使用 DINOv2-Large FP16、DiT q8 block-only / group 64 / affine、VAE FP16。保留现有敏感张量精度、顺序 CFG、逐块加载和分批占据值查询。
- 仅使用已有授权的 Baseline 开发签名。iPad、12 GiB iPhone、Full Paint、公开分发、Increased entitlement 和精确 Jetsam 上限各自验收。移动构建排除 `pymeshlab`。
- 原始权重只读，运行结果和回执使用新目录。此分支可独立构建、签名验收和回退。

## Review Focus

- Bundle 包含重复组件、越界路径、坏 hash、缺失或错误 dtype / group 的权重时，在推理前给出诊断。任务 1。
- 图像缺 alpha、无法解码或设置超出验收范围时，返回输入错误。任务 2。
- 取消、切后台和资源不足引发单一停止终态，释放 MLX 缓存，已有 GLB 保留。任务 3、4。
- 非法几何、写入中断和重复运行 ID 无法发布损坏结果或覆盖旧 GLB。任务 2、3。
- 连续三次必须来自同一前台进程，暖轮热状态与采样峰值不能被缺失或截断的日志掩盖。任务 4。

## 文件职责

| 路径 | 职责 |
|---|---|
| `experiments/apple-mobile-runtime/model-bundle-v2/{convert.py,verify.py}` | 登记与复核两份现有 dense Shape 组件 |
| `Hunyuan3DKit/Sources/Hunyuan3DKit/ShapeBundle.swift` | Bundle v2 的 Shape 选择、完整性与张量约定校验 |
| `Hunyuan3DKit/Sources/Hunyuan3DKit/{ShapeOnly.swift,ShapeSurface.swift}` | 共享请求、分阶段执行、几何检查及 GLB 写出 |
| `Hunyuan3DKit/Sources/BlockFixture/{ShapeFixture.swift,ShapeAlphaFixture.swift}`、`Sources/BlockParity/main.swift` | 生成与只读校验夹具，经 Probe 与 macOS 使用 |
| `experiments/apple-mobile-runtime/memory-probe/{MemoryProbeApp.swift,MemoryProbeCore.swift,collect_device.py}` | 前台准入、停止、终态与采集 |
| `Hunyuan3DKit/fixtures/{shape_port.py,shape_packed.py}` | 离线输入、配对数值、几何和三轮资源验收 |

## 任务 1 · Shape Bundle v2

**接口**。新增 `ShapeBundle.validate(at directory: URL) throws -> ShapeBundle`，返回 `conditioner`、`dit`、`vae` 三个已校验的 `URL` 与 `manifestSHA256`。生产 ID 为 `shape-conditioner-dinov2l-float16`、`shape-dit-q8-blocks-only`、`shape-vae-decoder-float16`。Manifest 保持 `version: 2`。

- [x] 从 `feat/apple-mobile-runtime` 当前 spec 派生 `feat/hunyuan3dkit-shape-alpha` worktree。按路径复制 Package、必要夹具、Baseline 宿主和 v2 工具，复用 `tools/quality_demo/native_*` 下被 C/C++ 包装层引用的源码。保留从同一份 MSL 生成的 Package 和宿主所需 `.metallib`。归档构建产物、原始证据、权重和签名材料留在实验位置。
- [x] 在 `ShapeAlphaFixture.swift` 加入只读小型 manifest 样本场景。`BlockParity --shape-alpha-self-test FIXTURE_DIR` 对缺组件、重复 ID、`..`、symlink 越界、错误字节长、错误 SHA-256、非 affine q8/g64、受保护投影 packed、sidecar 类型错误及摘要有效但结构不支持的 DINO 张量逐一失败。用真实 Bundle 验证三个路径及清单摘要。
- [x] 为转换器登记现有 `mlx-bundles/shape/shape-conditioner-dinov2l-float16.safetensors` 和 `shape-vae-decoder-float16.safetensors`。使用已有 v2 metadata 和同名张量。保留 DINO 位置嵌入 FP32 及 `dinov2_config_json`，VAE 保持 FP16。`verify.py` 核对源文件和输出，SHA-256 流式计算。Swift 校验格式、所选单文件路径、大小、摘要和 Safetensors header。只读使用 bundle 并在计时前完成验证。
- [x] 用真实的三个组件生成与校验。Swift 可执行文件由任务 2 的 macOS 构建命令产出，此处先构建 `BlockParity`，再执行 `--shape-bundle-validate`。记录新 manifest、payload 摘要和两个校验器的回执。提交 bundle 与本地验收更改。

  ```sh
  rtk proxy "$PYTHON" experiments/apple-mobile-runtime/model-bundle-v2/convert.py \
    --artifacts "$ARTIFACTS_ROOT" --output "$BUNDLE" \
    --component shape-conditioner-dinov2l-float16 \
    --component shape-dit-q8-blocks-only \
    --component shape-vae-decoder-float16
  rtk proxy "$PYTHON" experiments/apple-mobile-runtime/model-bundle-v2/verify.py \
    "$BUNDLE" --artifacts "$ARTIFACTS_ROOT"
  rtk proxy "$BLOCK_PARITY" --shape-bundle-validate "$BUNDLE"
  ```

## 任务 2 · 共享生成、原子发布与数值夹具

**接口**。保留 `ShapeOnly.generate(foreground:conditioner:dit:vae:steps:resolution:seed:progress:)`。新增 `ShapeFixture.runAlpha(directory: URL, outputRoot: URL, runID: UUID, progress: (String) throws -> Void) throws -> URL`。`directory` 中包含 `foreground.png`、`settings.json` 与 `bundle/manifest.json`，返回 `outputRoot/<runID>/shape.glb`。`BlockParity --shape-alpha INPUT_ROOT OUTPUT_ROOT` 复用此入口并生成 run ID。

- [x] 扩展 self-test 检查无 alpha／无法解码的图片、错误 `steps/resolution/seed`、空网格、NaN、开边、绕序冲突、非正体积及重复 run ID。构造临时输出写入失败场景，断言没有发布该次 `shape.glb` 且先前文件哈希不变。
- [x] 把生成限于已校验的 bundle 和输入。沿用 `ShapeOnly` 主线，按 `validation`、`conditioning`、`denoising`、`decoding`、`surface`、`export` 发阶段事件。保留块和 query 批次事件以支持采样与取消。为 `ShapeSurface` 增加拓扑和有符号体积检查。使用新运行目录中的同卷临时文件，经检查后原子发布 `shape.glb`。已存在目标路径则失败。所有失败保留阶段信息。
- [x] 为 macOS 夹具添加固定 FP16 初始 latent、由 PoC `ShapeDiT.denoise` 生成的同一时间表和实际网格坐标。保留公共 seed API。`shape_port.py` 和 `shape_packed.py` 读取相同张量与量化权重，分开比较 conditioning、首步 21 块预测、去噪后 latent、VAE 占据值、固定占据值的表面提取与完整 GLB。Swift 与 Python 共享输入和坐标约定，输出各阶段 NRMSE 与几何指标。数值门槛为 conditioning、首步预测、VAE 占据值各≤0.01。
- [x] 在 `Hunyuan3DKit/` 用 `xcodebuild -scheme BlockParity -destination 'platform=macOS' -derivedDataPath "$MAC_BUILD" build` 构建。执行 `--shape-alpha-self-test` 及真实 DINO、q8 prediction 和 VAE 的既有 fixture 命令，归档 JSON 和日志。提交共享生成与 fixture 更改。

## 任务 3 · MemoryProbe 前台会话与回执

**接口**。继续用 `--probe-shape-generate`，输入 `Documents/shape-generate/{foreground.png,settings.json,bundle/}`。输出每次的 `Documents/shape-runs/<runID>/{shape.glb,receipt.json,telemetry.jsonl}`。成功精确记录一个终态，取消／失败只保留该次回执与遥测。初始阶段、核心推理阶段、释放后的内存分别采样。

- [x] 共享 fixture 覆盖 383 MiB 停止、384 MiB 继续、thermal `critical` 停止、取消原因、切后台原因及发布前取消。设备成功和四项负例的遥测验证单次释放。
- [ ] 同一前台会话的并发第二请求有 `!isRunning` 源码守卫，缺少独立双请求回执。
- [x] 在 `MemoryProbeApp.swift` 接入取消操作和前台状态，在 `MemoryProbeCore.swift` 将停止原因经线程安全状态传给生成回调。每个请求分配新 ID，完成时恢复缓存策略并 `Memory.clearCache()`。校验、核心生成和总等待时间分别计量，核心计时从 conditioning 到 GLB 发布。`receipt.json` 记录设备／系统、二进制和模型摘要、输入摘要、实际策略、seed／采样参数、阶段耗时、采样峰值、MLX allocator、内存余量、热状态、终止原因与成功 GLB 哈希。日志含 PID、运行 ID、块／查询序号和释放采样。
- [x] 运行 `xcodebuild -project "$PROBE/MemoryProbe.xcodeproj" -scheme MemoryProbeBaseline -configuration Baseline -sdk iphoneos -destination 'generic/platform=iOS' -derivedDataPath "$IOS_BUILD" CODE_SIGNING_ALLOWED=NO build`。检查部署目标 `17.0`、锁定 MLX 依赖、链接清单与运行权限。用已有开发签名对单个测试设备验收，记录签名检查结论。签名或设备不可用时，将真机步骤标记 **Blocked**，继续完成 macOS 夹具。提交宿主更改。

## 任务 4 · 真机连续生成与几何签收

**接口**。`collect_device.py` 保留每次的原始 device JSON 和退出依据。`shape_port.py summarize-alpha RUNS_DIR` 读取三份有序 robot 回执和 JSONL，检验同一 PID、独立 run ID、完整事件与阈值。`review-glb` 生成两行四视角和结果 JSON。

- [x] 用合成日志验证汇总器对 PID 变化、事件截断、缺释放记录、缺少 630 个块或末批 35,937 坐标查询、任一轮超 900 s 或超过 1,536 MiB、任一 `critical`／资源停止均返回失败。三轮同进程且均达标时才签出通过。
- [x] 固定 `round2-low-memory/results/full-02/{robot,aloe}/baseline/foreground.png` 的 RGBA 输入哈希。评审前保存关键结构清单，包括 robot 的眼部、附件和至少一个主要开口，aloe 的细叶与叶片间隙。用同一输入、latents、时间表和网格坐标建立 Python q8 参考。分别保存两行四视角法线图、轮廓 IoU、对称 Chamfer 20k 点、欧拉数和连通分量。单独记录固定占据值时的提取差异。
- [x] 在 iPhone 16 Pro Max Baseline 上用本地权重离线验证 q8 MoE 单块及两个前景样本。robot 从 `nominal` 启动，在同一前台进程依次执行三次，释放后立即触发下一轮。每轮核心时间≤900 s，计算阶段采样峰值≤1,536 MiB，全程无 `critical`、资源停止或崩溃。归档冷读与暖读、每步耗时、阶段采样及物理回落。每次生成用 `shape_port.py check-glb` 独立验收有限顶点、非空、水密、绕序和正体积。
- [x] 运行切后台、用户取消、模型缺失及模型损坏四个真机测试。用复制到测试目录的权重构造错误。对照已有 GLB 哈希、失败分类和释放日志。核对两张前景的人工签收，任何预先确认的关键结构缺失均暂停 Alpha 签收。将摘要、重放命令、候选 SHA、签名条件、运行 ID 和已知限制更新到 `Hunyuan3DKit/README.md`，原始证据归档在新运行目录。

**复测记录**。48 格用于独立诊断，已完成真机资源采集与同网格几何对照。32 格 Mac 固定占据值复放把主要偏差定位到等值面提取。共享面轮廓候选保留 15 步、32 格、seed 42，已通过 macOS 和 iOS 17 构建及同一 iPhone 上的 aloe 关键结构复核。合成周期场的拓扑差异保留为生产提取的研究项。见 [验收结果与证据](../../../Hunyuan3DKit/README.md#iphone-16-pro-max-acceptance)。

**历史记录，持续时延门槛未通过**。同一签名候选在 iPhone 16 Pro Max 离线生成 aloe，通过几何和哈希复核。robot 在同一前台进程完成前两轮，暖轮核心 963.65 s，超过 900 s 门槛 63.65 s，因此未启动第三轮。DiT 阶段增加 82.05 s。两轮输出一致，且清空 MLX cache。

**历史诊断计划**。在共享 Swift DiT 入口按块记录 Safetensors 建图、权重求值与 GPU 执行。当前权重读取具有惰性，拆分求值本身会改变时间分布，应与原计时口径配对。先在 Mac 端固定张量验证数值和驻留量，再用同一 iPhone 热状态对照首轮与暖轮。若实测表明重复读取占比足够，评估两个 CFG 分支按块复用同一组已加载权重，并重新检查两条分支同时保留 skip 的物理峰值。保持 15 步、32 格和现有门槛。

**Verified，最终默认入口签包**。候选 bc8d78e 的 macOS 数值门槛和 iPhone 16 Pro Max 离线验收通过。robot 三轮核心耗时 609.80／611.01／606.94 s，最高峰值为 694.44 MiB，aloe 核心耗时 585.21 s。两种 GLB 均复用已确认的几何签收。四项停止与失败路径及 15 份历史 GLB 回读通过。[最终验收和原始证据](../../../Hunyuan3DKit/README.md#compact-moe-alpha)
