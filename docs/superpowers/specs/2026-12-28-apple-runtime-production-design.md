# Apple Runtime · macOS Quality 与 Shape Only Alpha

日期 2026-12-28。设计基线 `54f20ee`。首批交付范围和验收阈值已确认。Round 2 的证据支持以下两个目标结束可行性调研并进入正式开发。

## 目标与范围

- **macOS Quality** 面向现有 Apple Silicon MLX CLI 用户。用相同权重和生成参数降低 Paint 内存压力，保持成品可复现，并提交独立 PR。
- **Shape Only Alpha** 面向能访问本地权重和签名测试设备的内部开发者。通过 Hunyuan3DKit 在 iPhone 16 Pro Max 上从预分割 RGBA 生成无纹理 GLB。测出可重复的内存、耗时和几何边界，为后续产品验收提供基准。
- **共享边界** 优先复用 Bundle v2、C ABI 图像算子、MSL 源码、输入夹具和指标。Apple 平台的设备能力、资源检查、输入输出路径由各宿主提供。保留 Python MLX 参考实现，Swift 核心由 macOS fixture 和移动宿主共同运行。
- **本阶段之外** 普通照片分割、完整 Paint、全套执行档、公共 App、iPad 支持承诺、Swift 替换默认 macOS 推理、模型分发与定价。最小兼容 Mac 容量和移动端精确 Jetsam 上限继续以实机证据为准。

所有权重从共享 `artifacts` 只读复用。产物写入独立路径。默认 CLI、Gradio、Torch 和非 Apple Silicon 行为与基线兼容。策略在单次请求内生效。禁止静默改变精度、步数或分辨率，或在运行时隐式改用其他后端。

## 架构选项

| 方案 | 可交付内容 | 代价 |
|---|---|---|
| **推荐 · 两条交付线，共享数据和原生部件** | Quality 以 Python MLX 小补丁合入。Swift 先完成 Shape Only Alpha。两端共用权重约定、夹具、图像与几何核心 | 过渡期同时维护 Python 参考和 Swift 实现，需要分阶段对齐并版控夹具 |
| 一次性迁移到共享 Native Runtime | 以 Swift 核心替换 macOS 与移动端模型编排 | 当前 Swift Paint 只验证单块，迁移会使 Mac 优化合入依赖完整移动端管线 |
| 长期保留独立移动 Runtime | 由 iOS 自行维护模型格式、算子及调度 | 初期耦合少，但后续数值回归、权重和优化需要重复维护 |

推荐方案沿用 Round 2 的独立交付决策。第一条主线 PR 范围只含 macOS Quality。Alpha 使用独立开发分支和签名验收，两条工作可并行。

## macOS Quality

### CLI 契约

```sh
UV_PROJECT_ENVIRONMENT=.venv uv run --no-sync cli --image assets/demo.png \
  --output-dir outputs/quality-run --execution-policy quality
```

| 策略 | 现有 MLX 入口的行为 |
|---|---|
| `default`，含省略参数 | 完整 Reference UNet、VAE 原有 encode 路径与 decode chunk 2，保留批量 CFG |
| `quality` | 精简 FP32 Reference UNet，确定性 VAE encode/decode chunk 1，保留批量 CFG、现有模型精度及生成参数 |

在现有 MLX 生成入口解析策略并交给 `MLXPaintPipeline`。报告记录实际策略。复用现有 Reference UNet bundle 并核对精简构造的完整张量键和形状。保留已有 Python 调用方的默认值和非确定性 encode 的既有语义。Torch 后端保持既有参数校验，Quality 仅在独立 MLX CLI 提供。

### 合入门槛

1. 发布候选在同一台 M5 Pro 48 GiB 上用正常 CLI 运行 robot、coffee、aloe，每图成对比较 `default` 和 `quality`。固定输入、前景、权重哈希、种子、Shape 30 步、Paint 15 步及导出参数。两份 Shape 和 PBR GLB、12 张 Paint 结果及嵌入的 albedo／metallic-roughness 须逐字节一致，四视角像素须一致。核对省略策略与显式 `default` 解析相同，并用 `54f20ee` 的正常 CLI 对照验证默认行为。
2. 用同一正常 CLI 对 robot 依次执行 `default → quality → quality → default`，每次开启新进程并固定工具链、采样与计时边界。记录 live XNU `phys_footprint`、MLX 峰值、Shape／Paint／总耗时。**合入阈值**为 Quality 的两次进程峰值均值至少下降 15%，总耗时均值增幅不超过 5%。守卫拦截、复跑和异常样本保留原始回执。输入、权重、依赖、代码与执行口径完全匹配的回执可复用。
3. 通过 launcher、MLX 入口、VAE 分块、Torch-free 导入及 CFG 定向回归。检查今次快照新增的报告字段可由现有读取方处理。PR 带代码、测试、README 使用说明及短验收摘要。完整测量目录和权重软链留在实验工作树。
4. 出现严格等价或时延门槛失败时，暂停 Quality 合入并保留证据。使用方通过省略参数或显式 `default` 回退。合入后发现回归时独立回退该 PR。

**Verified**。macOS Quality 已独立合入主干。正常 CLI 的 robot、coffee 和 aloe 产物通过严格等价与默认兼容检查。robot 受控 ABBA 平均 XNU 峰值从 17.20 降至 12.54 GiB，端到端均值从 174.66 降至 172.23 s。首次 ABBA 的 7.18% 时延回归保留在原始证据中。[macOS Quality 验收](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/macOS-MLX-Quality-2026-12-29)

## Hunyuan3DKit Shape Only Alpha

### 使用方式与产物

从现有 MemoryProbe 的开发签名宿主进入，通过固定命令和独立运行目录接收一张预分割 RGBA、一个本地 Shape bundle 与显式配置。一次只接受一个前台请求。首个支持的配置沿用设备 PoC 的 15 步、32 格密集网格及 seed 42，验证另一个分辨率时使用独立运行标签。生成过程可查看阶段和进度，成功后导出 `shape.glb` 与机器可读运行回执。界面沿用现有探针入口。

### 核心与宿主分工

| 边界 | 本阶段责任 |
|---|---|
| Model Bundle | 使用 Bundle v2 清单标识 Shape DiT q8、Shape DINOv2-Large FP16 和 Shape VAE FP16。现有 v2 已验证 q8 DiT。Alpha 补齐另外两份现有权重的组件登记，保持 schema v2。校验路径、文件大小和 SHA-256，验证位数、group 64、affine 布局及敏感投影精度。校验在推理计时前完成，并单列耗时 |
| Shape 核心 | RGBA 预处理 → DINOv2-Large → 顺序 CFG 的 Shape DiT → VAE 占据值 → 等值面 → GLB。沿用共享 Swift 包、锁定的 mlx-swift 0.33.1、q8 逐块执行、分批占据值查询和现有网格提取，独立测量每项替代方案 |
| Platform Adapter | 处理前台生命周期、取消、内存与热状态、只读模型位置和可写输出。macOS fixture 使用同一个核心和固定张量输入。iPhone 测可用进程内存与热状态。出现 critical、剩余可用内存低于 384 MiB、用户取消或切后台时，在下一个块或查询边界停止 |
| 状态与错误 | 依序记录校验、conditioning、denoising、解码、提取、导出和终态。模型缺失、格式不支持、无效图像、资源停止、用户取消和 GLB 导出失败分别给出诊断。导出到运行目录临时文件，经几何校验后原子发布。失败或取消保留遥测，旧结果仍可读取，新任务使用新的运行 ID |

每次记录运行 ID、设备与系统、二进制与模型摘要、输入摘要、请求和实际策略、seed、采样参数、逐阶段耗时、XNU 采样、MLX allocator 峰值、内存余量、热状态、终止原因与 GLB 哈希。采样峰值按采样频率解释。包含校验与导出的用户等待时间和核心生成时间分别记录。

### 分阶段验收

1. **构建和数值。** macOS 与 iOS 17 部署目标构建通过。Mac 使用 Python MLX oracle 比较 DINOv2-Large、21 块 q8 首步预测和 VAE 占据值，固定输入张量和权重，各阶段 NRMSE ≤0.01。对同一个真实 q8 MoE block 保留 iPhone 对照。固定初始 latent、时间表和网格坐标，分别比较去噪、等值面提取及最终 GLB。端到端差异不能直接归因于某一种量化或提取算法。
2. **真机功能。** Baseline 签名运行，无网络时可使用已存本地权重。至少覆盖 robot 和一个有细结构的前景样本。robot 在同一前台进程连续三次成功，每轮记录热状态起点和释放后的驻留量。每个 GLB 可独立读取、顶点有限、非空、水密、绕序一致、有正体积。失去前台、取消和缺失／损坏模型各验证一次，确认资源释放、状态可追踪且已有 GLB 保留。
3. **真机资源。** **Alpha 门槛**为从 `nominal` 热状态启动首轮，同一进程连续完成三次 15 步 robot，轮间沿正常回收流程立即发起下一轮。每轮从 conditioning 开始到 GLB 成功发布≤900 s，计算阶段的 XNU 采样峰值≤1.5 GiB，全程无 `critical`、资源停止或崩溃。记录每轮热状态起点、每步耗时、释放后的物理驻留量，以及含模型校验的总等待时间。计算阶段在 DiT 块、占据值查询批次和阶段交接处采样。归档冷读与暖读条件，13.7 分钟量级仅作为内部基准。
4. **几何评审。** 对 robot 与细结构样本保存双行四视角法线图、轮廓 IoU、20k 点对称 Chamfer、欧拉数和连通分量。验收前固定细结构样本及各输入的关键结构清单。用同输入、固定初始 latent、相同采样配置的 Python q8 结果作参考。两份样本均需人工签收，任何预先列入的关键结构缺失均暂停 Alpha 签收。没有同配置真机对照的 iPad、12 GiB iPhone 仍为 **Blocked**。
5. **发布边界。** Alpha 可在内部以隔离的本地模型与签名配置验收。移动构建排除 `pymeshlab`。后续减面沿用 `meshoptimizer` 候选。面向用户的交付须另行验收普通图像输入、体验时延和目标设备，并审核模型授权地域、分发条款与完整依赖。Full Paint 继续单独立项。Increased entitlement 与系统 Jetsam 证据为独立门槛，使用 Baseline 完成 Alpha。

**Verified**。候选 `8e8283c` 在 iPhone 16 Pro Max Baseline 完成同一前台进程的三轮 robot 生成，核心时间 788.6–863.8 s，阶段采样 XNU 峰值 772.1–777.5 MiB。三份白模均水密且字节一致。真机 q8 MoE 单块数值对照及取消、后台、缺失和损坏模型四个用例通过。 [Shape Only Alpha 验收](../../../Hunyuan3DKit/README.md#iphone-16-pro-max-acceptance)

**Verified**。候选 `8e8283c` 在飞行模式开启、Wi-Fi 和蜂窝关闭时生成 aloe 白模。核心时间 875.15 s，阶段采样 XNU 峰值 772.03 MiB。GLB 水密、绕序一致并且体积为正。

**Verified，32 格候选几何复验**。四面体基线的外伸细叶有局部断点。共享面轮廓候选在同一 iPhone 上恢复了细叶的可见连续性，保留主要叶片间隙，四视角轮廓 IoU 为 0.947–0.967。 [四视角与采集口径](../../../Hunyuan3DKit/README.md#iphone-16-pro-max-acceptance)

**Verified，32 格候选真机异常路径**。同一个签名二进制完成取消、切后台、缺失模型和损坏模型四项复验。四项均释放 MLX cache，且无新 GLB。 [验收回执索引](../../../experiments/apple-mobile-runtime/memory-probe/README.md#shape-only-alpha)

**历史时延门槛未通过**。首个 32 格面轮廓候选离线生成的 aloe 与已评审 GLB 字节一致。robot 在同一进程完成前两轮，核心耗时为 881.33 s 和 963.65 s。第二轮阶段采样峰值为 769.67 MiB，因核心耗时超出 900 s 停止三连跑。两轮增加的 82.33 s 中有 82.05 s 来自 DiT 去噪，表面提取均约 0.025 s。[真机测量与运行 ID](../../../Hunyuan3DKit/README.md#iphone-16-pro-max-acceptance)

**Verified，最终 Shape Only Alpha**。MoE 压缩候选 `bc8d78e` 通过 macOS 和 iOS 17 构建，以及 iPhone 16 Pro Max 个人开发 Baseline 签名验收。默认入口在同一前台进程离线连续完成三轮 robot，核心耗时 609.80／611.01／606.94 s，最高阶段采样 XNU 峰值 694.44 MiB。离线 aloe 核心耗时 585.21 s、峰值 684.99 MiB。两个样本均与各自已评审的 GLB 字节一致。四项停止与失败路径通过，网络和输入已恢复，15 份旧 GLB 哈希一致。Mac 固定输入的 DINO、首步预测和同 latent VAE 均通过 0.01 NRMSE 门槛。完整去噪与 Python 对照仍有数值和拓扑差异。[最终 Alpha 验收](../../../Hunyuan3DKit/README.md#compact-moe-alpha)

**Verified，48 格诊断**。同一 iPhone 使用独立的 48 格配置完成 aloe，核心耗时 834.84 s，阶段采样 XNU 峰值 774.22 MiB。局部连续性改善，同为 48 格的 Python 参考对照 IoU 为 0.941–0.961，欧拉数由 2 变为 −36，较细边缘仍有锯齿。设备已回读恢复默认 32 格与 robot 输入。

**Verified，macOS 固定占据值复放**。保留 32 格，在同一占据值上更换提取器，可复现四面体提取的锯齿和拓扑偏移。Swift 面轮廓候选对 aloe 和 robot 的 IoU 分别达到 0.970–0.977 和 0.981–0.984，并通过水密与绕序验证。合成周期场的 Euler 与 Lewiner 实现所得结果有差异，生产级提取仍需覆盖内部歧义。

## 共享落点与验收归档

从共享数据开始收敛。Bundle v2 记录模型版本和 affine 规则。回归夹具同时供 Python MLX 和 Swift 使用。C/C++ 和 MSL 同源，编译产物按平台生成。先记录宿主请求与实际执行策略，随后按经过验证的峰值和余量确定 Adaptive Device Profile。跨平台共享 Swift 实现的覆盖范围随 Shape 和 Paint 各自通过验收逐步扩大。

长期生产核心统一到 Hunyuan3DKit。macOS、iOS 和 iPadOS 共用 Swift Shape、Paint 模型实现及编排。平台适配层提供设备能力、生命周期、存储和执行策略。Python MLX 继续提供 macOS 生产入口、数值基线和迁移回退，默认入口迁移单独验收同参数画质、速度、稳定性和兼容性。

移动端 PBR 作为同一包中的独立 Paint 阶段开发，输入为 Shape GLB 与参考图。先在 Mac 上固定网格对齐多视角条件、去噪、VAE 解码、UV 烘焙和材质导出，再验证真机内存和持续热状态。调度先提交 Shape GLB 并释放 Shape 模型，随后按资源预算启动 Paint。

macOS 后续以独立 PR 验收驻留与回收、量化和可选配置。使用研究工作树的 `docs/research/apple-mobile-runtime/25-macos-benchmark-matrix.md` 对比内存、模型体积、时延、画质、持续性能和批量吞吐。Ultra、Balanced、Low Memory 与 macOS Shape Only 继续逐档验证。16 GiB 容量可行性及其他未实测容量档保持 **Estimated**。这些优化独立于移动端 Full Paint 验收及对外发布。

原始 JSONL、失败回执、生成物、同配置对照与人工评审记录按运行 ID 留存。报告分别标注 **Verified**、**Documented**、**Estimated**、**Hypothesis** 或 **Blocked**。合并每条线时附独立验收摘要，注明测试基线、候选提交、输入与权重摘要、运行 ID 和原始证据路径。当前证据位置如下，完整目录保存在实验工作树。

- macOS Quality 正常 CLI、两轮 ABBA 和测试回执位于 `experiments/apple-mobile-runtime/round2-low-memory/results/quality-release-9394D5/`。
- Alpha 候选在 Mac 上的真实 bundle、构建、共享入口和固定 latent 对照位于 `experiments/apple-mobile-runtime/model-bundle-v2/alpha-acceptance-RmDCps/`。
- Alpha 真机签名、逐轮回执和配对图位于 `experiments/apple-mobile-runtime/memory-probe/evidence/shape-alpha-device-2_1lxlr0/`。
- 现有 v2 清单、转换和重载证据位于 `experiments/apple-mobile-runtime/model-bundle-v2/`。

### 已确认的交付约定

- Alpha 采用预分割 RGBA 和现有探针宿主，首发验收只覆盖 iPhone 16 Pro Max Baseline。
- Mac 合入门槛采用降峰≥15% 与时延回归≤5%。Alpha 以 900 s、1.5 GiB 阶段采样峰值及连续三次成功为本阶段的内部验收阈值，两份样本均通过关键结构人工评审。
- 测量脚本实现、缓存间隔、文件布局和诊断文本可由实施阶段确定，前提是维持上述行为和验收口径。

[macOS Quality 实施计划](../plans/2026-12-28-macos-quality.md) · [Hunyuan3DKit Shape Only Alpha 实施计划](../plans/2026-12-28-shape-only-alpha.md)
