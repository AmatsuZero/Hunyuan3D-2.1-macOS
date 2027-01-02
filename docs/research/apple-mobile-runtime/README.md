# Hunyuan3D Apple Mobile Runtime (`Hunyuan3DKit`) — 技术预研文档索引

> 调研日期：2026-12-28 · 基线仓库：`HEAD = 54f20ee` · 测试主机：Apple M5 Pro (`applegpu_g17s`), 48 GiB, macOS 27.3.1, Xcode 27.3, `mlx==0.32.4`  
> 实验与证据位于 [`experiments/apple-mobile-runtime/`](../../../experiments/apple-mobile-runtime/)，共享原生 PoC 位于 [`Hunyuan3DKit/`](../../../Hunyuan3DKit/)。两者复用现有模型权重，生产 macOS 入口采用原有默认策略。

## Round 2 结果入口

- macOS 独立验收见 [优化实测](23-macos-optimization-opportunities.md) 与 [容量和性能矩阵](25-macos-benchmark-matrix.md)。
- iOS/iPadOS 可行性见 [设备矩阵](17-device-feasibility-matrix.md)、[PoC 实测](15-poc-results.md) 与 [风险登记](18-risk-register.md)。
- iPhone 16 Pro Max 的首个水密 [Shape GLB](../../../Hunyuan3DKit/fixtures/evidence/shape-only-01/shape.glb)、[四视角参考](../../../Hunyuan3DKit/fixtures/evidence/shape-only-01/device-shape-four-views.png) 与 [原始真机遥测](../../../Hunyuan3DKit/fixtures/evidence/shape-only-01/shape-generate.jsonl) 已归档。
- 共享 Runtime 见 [跨平台契约](24-cross-platform-optimization-strategy.md) 与 [独立交付路线图](26-optimization-delivery-roadmap.md)。
- 最终交叉核验与定向单测见 [交付核验日志](../../../experiments/apple-mobile-runtime/round2-low-memory/results/reference/round2-final-validation.log) 和 [单测原始日志](../../../experiments/apple-mobile-runtime/round2-low-memory/results/reference/round2-focused-tests.log)。

## 证据等级约定

- **Verified**：已通过源码审计、本机 M5 Pro 实测、交叉编译或工具输出验证。
- **Documented**：由官方源码、文档、许可证或历史交接明确支持。
- **Estimated**：基于模型字节数、实测增量或硬件规格估算。
- **Hypothesis**：尚未验证的技术假设。
- **Blocked**：受真机硬件、签名环境或缺失工具链组件限制，当前无法验证。

## 文档导航

| 编号 | 文档 | 核心内容 |
|---|---|---|
| 00 | [00-executive-summary.md](00-executive-summary.md) | **总览、15 个必答问题与 Conditional Go 决策** |
| 01 | [01-background-and-objectives.md](01-background-and-objectives.md) | 项目背景、长期目标与硬件规格复核 |
| 02 | [02-current-runtime-audit.md](02-current-runtime-audit.md) | 现有 Runtime 架构图、时序图与依赖矩阵 |
| 03 | [03-model-and-operator-inventory.md](03-model-and-operator-inventory.md) | 精确参数量、权重字节数、内存对象分类 |
| 04 | [04-mlx-swift-compatibility.md](04-mlx-swift-compatibility.md) | `mlx-swift 0.33.1` 与 51 个 MLX API 兼容矩阵 |
| 05 | [05-ios-memory-and-jetsam.md](05-ios-memory-and-jetsam.md) | Jetsam、Entitlements、设备预算与 Memory Probe |
| 06 | [06-memory-profiling-results.md](06-memory-profiling-results.md) | M5 Pro 24 阶段内存与耗时 Profiling + 图表 |
| 07 | [07-quantization-research.md](07-quantization-research.md) | DiT / UNet / DINOv2-Giant 量化实测（含 `t_embedder` 陷阱与 30 步 GLB 评测） |
| 08 | [08-low-memory-inference.md](08-low-memory-inference.md) | 分块、顺序 CFG、死权重剔除、生命周期与参数降级 |
| 09 | [09-native-dependency-audit.md](09-native-dependency-audit.md) | 2,137 行原生代码审计与 iOS 17 arm64 编译验证 |
| 10 | [10-runtime-architecture-options.md](10-runtime-architecture-options.md) | 方案 A / B / C / D 横向对比 |
| 11 | [11-target-runtime-architecture.md](11-target-runtime-architecture.md) | `Hunyuan3DKit` 分层架构与阶段释放契约 |
| 12 | [12-adaptive-device-profiles.md](12-adaptive-device-profiles.md) | 7 档 Adaptive Device Profile 与降级恢复 |
| 13 | [13-model-distribution.md](13-model-distribution.md) | Managed Background Assets、分片存储与 Model Manifest |
| 14 | [14-community-and-prior-art.md](14-community-and-prior-art.md) | Draw Things、Core ML、DiT 量化论文与 3D 生态 |
| 15 | [15-poc-results.md](15-poc-results.md) | iOS 编译 PoC、MemoryProbe 与 `mlx-swift` 骨架验证 |
| 16 | [16-quality-and-performance.md](16-quality-and-performance.md) | 评估体系、30 步 Shape 量化几何指标与基准命令 |
| 17 | [17-device-feasibility-matrix.md](17-device-feasibility-matrix.md) | 最终 12×4 跨设备可行性矩阵 |
| 18 | [18-risk-register.md](18-risk-register.md) | 技术、硬件、工具链与法务风险登记册 |
| 19 | [19-implementation-roadmap.md](19-implementation-roadmap.md) | Phase 0–4 分阶段路线图 |
| 20 | [20-license-and-distribution.md](20-license-and-distribution.md) | Hunyuan3D 地域限制、RAIL++、GPL 规避与合规清单 |
| 21 | [21-open-questions.md](21-open-questions.md) | OQ-01 至 OQ-10 开放问题清单 |
| 22 | [22-next-round-research-plan.md](22-next-round-research-plan.md) | 第二轮验证计划与 Go/No-Go 门禁 |
| 23 | [23-macos-optimization-opportunities.md](23-macos-optimization-opportunities.md) | macOS 低内存、画质、持续性能与批量收益 |
| 24 | [24-cross-platform-optimization-strategy.md](24-cross-platform-optimization-strategy.md) | 共享 Runtime、平台适配与可配置执行策略 |
| 25 | [25-macos-benchmark-matrix.md](25-macos-benchmark-matrix.md) | Mac 容量矩阵、四种 Runtime 与指标口径 |
| 26 | [26-optimization-delivery-roadmap.md](26-optimization-delivery-roadmap.md) | macOS 优化与移动端移植的独立验收和交付 |
| 28 | [28-paint-device-validation-20261230.md](28-paint-device-validation-20261230.md) | iPhone 16 Pro Max 新 UUID Paint 真机双样本验收（Robot + Aloe） |
| 29 | [29-paint-parity-diagnosis-20261231.md](29-paint-parity-diagnosis-20261231.md) | 真机严格 parity 与构建 provenance 诊断 |
| 38 | [38-affine-bundle-audit-20261231.md](38-affine-bundle-audit-20261231.md) | DINO / Inner q8 bundle 的 packed layout 与 affine 反量化审计 |
| 39 | [39-paint-gpu-replay-20261231.md](39-paint-gpu-replay-20261231.md) | GPU-visible Paint 回放、dense baseline drift 与 q8 边界 |
| 40 | [40-paint-engine-current-source-device-replay-20261231.md](40-paint-engine-current-source-device-replay-20261231.md) | current-source iPhone 16 Pro Max 回放、结构覆盖与 q8 跨主机门禁 |
| 41 | [41-paint-baseline-drift-checkpoint-audit-20261231.md](41-paint-baseline-drift-checkpoint-audit-20261231.md) | 历史 dense baseline 的 checkpoint 级首个严格差异定位 |
| 42 | [42-paint-project-state-and-cleanup-gate-20261231.md](42-paint-project-state-and-cleanup-gate-20261231.md) | Project/Milestone 状态、current-source 回放与证据清理门禁 |
| 43 | [43-paint-up32-internal-diagnostic-20261231.md](43-paint-up32-internal-diagnostic-20261231.md) | `up_3_2_0` 内部观测 seam、默认行为回归与历史 trace 对比 |
| 44 | [44-paint-up32-stage-closeout-20261231.md](44-paint-up32-stage-closeout-20261231.md) | `up_3_2_0` 诊断阶段收口、真机状态与 Project/Milestone 门禁 |
| 45 | [45-paint-checkpoint-capture-20261231.md](45-paint-checkpoint-capture-20261231.md) | geometry 与 DINO 独立 checkpoint 采集、逐字节对照与历史 baseline 边界 |
| 46 | [46-paint-transformer-boundary-seam-20261231.md](46-paint-transformer-boundary-seam-20261231.md) | `up_3_2_0` transformer 内部 delta 观测 seam、macOS/iOS 构建与真机安装 |
| 47 | [47-paint-historical-swift-baseline-compare-20261231.md](47-paint-historical-swift-baseline-compare-20261231.md) | 历史 Swift trajectory 与历史 dense baseline 的正式比较及 drift 边界 |
| 47 | [47-paint-metaltoolchain-parity-gate-20261231.md](47-paint-metaltoolchain-parity-gate-20261231.md) | macOS/iPhoneOS MetalLib 与 BlockParity 编译门禁、资源哈希和当前边界 |
| 51 | [51-paint-current-source-dense-device-replay-20270101.md](51-paint-current-source-dense-device-replay-20270101.md) | current-source dense iPhone 回放、结构验收、资源释放与跨主机 parity 边界 |
| 63 | [63-paint-matched-baseline-20270101.md](63-paint-matched-baseline-20270101.md) | 历史/current Swift 同输入同 step 对照；外层投影结论由 #64 更正 |
| 64 | [64-paint-cfg-diagnostic-routing-20270101.md](64-paint-cfg-diagnostic-routing-20270101.md) | 修复顺序 CFG 外层诊断的分支编号，并复验历史/current 投影 |
| 65 | [65-paint-convolution-padding-20270101.md](65-paint-convolution-padding-20270101.md) | 定位 16×16 卷积补齐导致的首个局部差异，收窄剩余漂移 |
| 66 | [66-paint-up-boundary-20270101.md](66-paint-up-boundary-20270101.md) | 固定 Aloe step 11 对照：单独对齐中间 transformer 行数后，局部与整步输出逐位匹配 |
| 67 | [67-paint-paired-device-acceptance-20270101.md](67-paint-paired-device-acceptance-20270101.md) | 双样本真机质量门槛、完整 Mac 对照与内存释放 |
| 68 | [68-paint-scheduler-condition-isolation-20270101.md](68-paint-scheduler-condition-isolation-20270101.md) | 同噪声 scheduler 逐位重放与两例条件替换 |
| 69 | [69-paint-inner-unet-batch-order-20270101.md](69-paint-inner-unet-batch-order-20270101.md) | 冻结一步对照三路噪声、Python 批次形状与首个卷积边界 |
| 70 | [70-paint-inner-unet-conv2-freeze-20270101.md](70-paint-inner-unet-conv2-freeze-20270101.md) | 冻结 conv2 输入，检验该边界能否消除双样本漂移 |
| 71 | [71-paint-inner-unet-boundary-matrix-20270101.md](71-paint-inner-unet-boundary-matrix-20270101.md) | 冻结双样本，比较七个单点及联合替换对整步 guided 漂移的影响 |
| 72 | [72-paint-fused-dense-bias-probe-20270101.md](72-paint-fused-dense-bias-probe-20270101.md) | 冻结双样本检验 dense bias 拆分，并复核两平台 Metal 编译门禁 |
| 73 | [73-paint-groupnorm-precision-probe-20270101.md](73-paint-groupnorm-precision-probe-20270101.md) | 双样本冻结单步对照 Swift GroupNorm 局部及全量 FP32 |
| 74 | [74-paint-current-source-device-install-20270101.md](74-paint-current-source-device-install-20270101.md) | 当前源码在 iPhone 16 Pro Max 原地装机和 Paint GPU 烘焙冒烟 |
| 75 | [75-paint-frozen-step-cli-20270101.md](75-paint-frozen-step-cli-20270101.md) | 冻结 step14 CLI：双样本 batched/sequential 逐位一致与负例门禁 |
| 76 | [76-paint-current-source-paired-device-replay-20270101.md](76-paint-current-source-paired-device-replay-20270101.md) | current-source iPhone 16 Pro Max Aloe/Robot 双样本回放与 #13 验收边界 |
| 77 | [77-paint-frozen-operator-parity-20270101.md](77-paint-frozen-operator-parity-20270101.md) | 冻结 timestep/conv2 逐项校验与首个可比 spatial transformer 边界 |
| 78 | [78-paint-first-resnet-trace-20270101.md](78-paint-first-resnet-trace-20270101.md) | 冻结单步的首个 ResNet 捕获与卷积输入对照 |
| 79 | [79-paint-layernorm-metal-precision-20270101.md](79-paint-layernorm-metal-precision-20270101.md) | Metal LayerNorm 精度修复，Mac 双样本 15 步去噪逐位对齐 |
| 80 | [80-paint-precise-iphone-pair-20270101.md](80-paint-precise-iphone-pair-20270101.md) | current-source iPhone 16 Pro Max 精确双样本回放、旧手机 payload 对照与 #13 边界 |
| 81 | [81-paint-iphone-frozen-trajectory-20270101.md](81-paint-iphone-frozen-trajectory-20270101.md) | 两个冻结 Python 条件的 iPhone 15 步回放及单步诊断入口 |
| 82 | [82-paint-iphone-conv1-boundary-20270101.md](82-paint-iphone-conv1-boundary-20270101.md) | 冻结双样本确认 iPhone 图像支路首个可见位差在加偏置前的卷积 |
| 83 | [83-paint-conv1-isolated-replay-20270101.md](83-paint-conv1-isolated-replay-20270101.md) | 相同 FP16 操作数的 macOS/iPhone 冻结 conv1 孤立重放与完整 UNet 边界复核 |
| 84 | [84-paint-conv1-winograd-parity-20270101.md](84-paint-conv1-winograd-parity-20270101.md) | 真机确认关闭 Winograd 后冻结 conv1 跨平台逐位一致，及完整轨迹对照 |
| 85 | [85-paint-winograd-frozen-trajectory-20270101.md](85-paint-winograd-frozen-trajectory-20270101.md) | 两例真机冻结去噪验证 Winograd 开关的轨迹、峰值及适用范围 |
| 86 | [86-paint-robot-guided-step8-20270101.md](86-paint-robot-guided-step8-20270101.md) | 交叉换入 Mac / iPhone 的前一步 latent，隔离 Robot 第 8 步的跨步传播 |
| 87 | [87-paint-robot-early-step-drift-20270101.md](87-paint-robot-early-step-drift-20270101.md) | 固定 Robot 第 0、4 步，定位早期偏差及首个 spatial transformer 边界 |
| 88 | [88-paint-spatial-proj-in-isolation-20270101.md](88-paint-spatial-proj-in-isolation-20270101.md) | 隔离首个 spatial proj_in 的 macOS/iPhone dense matmul 差异 |
| 89 | [89-paint-spatial-proj-in-branches-20270101.md](89-paint-spatial-proj-in-branches-20270101.md) | 三路 CFG branch 的 spatial proj_in 跨设备一致性 |
| 90 | [90-paint-first-projection-substitution-20270101.md](90-paint-first-projection-substitution-20270101.md) | 真机替换首个投影后，冻结去噪误差未下降 |
| 91 | [91-paint-first-transformer-boundaries-20270101.md](91-paint-first-transformer-boundaries-20270101.md) | 固定首个 Transformer 输入，定位真机首处差异至自注意力增量 |
| 92 | [92-paint-self-attention-qkv-boundary-20270101.md](92-paint-self-attention-qkv-boundary-20270101.md) | 拆分首个自注意力的 Q/K/V、注意力输出和输出投影 |
| 93 | [93-paint-matched-qkv-gpu-20270101.md](93-paint-matched-qkv-gpu-20270101.md) | 真机固定 Q/K/V 后，首个注意力的跨端差异依然存在 |
| 94 | [94-paint-sdpa-dispatch-20270101.md](94-paint-sdpa-dispatch-20270101.md) | 固定 Q/K/V 后切换 Mac 的 Metal SDPA 内核，首个自注意力输出与 iPhone 逐位一致 |
| 95 | [95-paint-self-attention-output-projection-20270102.md](95-paint-self-attention-output-projection-20270102.md) | 同一 FP16 输入的独立回放复现首个自注意力输出投影的跨端位差 |
| 96 | [96-paint-reference-multiview-boundary-20270102.md](96-paint-reference-multiview-boundary-20270102.md) | Robot 冻结第 4 步 Reference 与 Multiview 首次投影、RoPE 和 SDPA 的跨端对照 |
| 97 | [97-paint-reference-multiview-delta-substitution-20270102.md](97-paint-reference-multiview-delta-substitution-20270102.md) | 真机对照分别和联合替换两路注意力增量，验证消费路径及整步差异 |
| 98 | [98-paint-gemm-k-order-20270102.md](98-paint-gemm-k-order-20270102.md) | 固定 K 分块累加筛选与拒绝结果 |
| 99 | [99-paint-dense-dispatch-20270102.md](99-paint-dense-dispatch-20270102.md) | Mac NAX/Steel dense AddMM 调度与 Robot frozen step 边界 |
| 100 | [100-paint-matmul-dispatch-20270102.md](100-paint-matmul-dispatch-20270102.md) | 无偏置 matmul、匹配输入 Q/K/V 与联合调度的 Robot 对照 |
| 101 | [101-paint-pr137-paired-replay-20270102.md](101-paint-pr137-paired-replay-20270102.md) | PR #137 打包修复后的 Aloe/Robot 双样本真机复验与 #13 阻塞边界 |
| 102 | [102-paint-metal-arch-nax-parity-20270102.md](102-paint-metal-arch-nax-parity-20270102.md) | `MLX_METAL_GPU_ARCH=applegpu_g16p` 逐位复现 iPhone 双样本 15 步去噪与 FP32 对照 |
| 103 | [103-paint-g16p-full-pipeline-audit-20270102.md](103-paint-g16p-full-pipeline-audit-20270102.md) | 原生 PR #137 管线下 `g16p` 逐模块核验：DINOv2 与 282/282 去噪张量逐位一致 |
| 104 | [104-paint-custom-metal-nofast-math-20270102.md](104-paint-custom-metal-nofast-math-20270102.md) | 为 `NormPow.metal` / `RoPE.metal` / `ReferenceGelu.metal` 启用 `-fno-fast-math`，三内核降至 0 位差 |
| 105 | [105-paint-pr141-nofast-device-pair-20270102.md](105-paint-pr141-nofast-device-pair-20270102.md) | PR #141 双样本真机复验：两例 `11/27` 条件逐位一致，Aloe `quality-v2.json` 通过 |
| 106 | [106-paint-pr141-74of74-eps-audit-20270102.md](106-paint-pr141-74of74-eps-audit-20270102.md) | PR #141 真机双样本 `148/148`（Aloe/Robot 各 `74/74`）逐位对齐与 `transformer_norm_eps` 根因核验 |
| 107 | [107-paint-reference-norm-eps-fix-20270102.md](107-paint-reference-norm-eps-fix-20270102.md) | 修复 `PaintReferenceUNet` `transformerNormEps: 1e-6`，双样本双架构 `64/64` 逐位一致且 `InnerUNet` 零回归 |
| 108 | [108-paint-pr145-unmodified-148of148-20270102.md](108-paint-pr145-unmodified-148of148-20270102.md) | PR #145 真机双样本相对未修改 `g16p` Python **`148/148` 逐位一致（`0.0`）**，及 `g17s`/`g16p` 同口径对照 |
| 109 | [109-macos-staged-loading-parity-20270102.md](109-macos-staged-loading-parity-20270102.md) | PR #146 macOS `low-memory` 分阶段加载实测：MLX 峰值 `-5,456.70 MiB (-47.7%)`，输出逐位一致 |
| 110 | [110-swift-offline-pipeline-e2e-20270102.md](110-swift-offline-pipeline-e2e-20270102.md) | 首个纯 Swift `Hunyuan3DKit` 离线端到端（`ShapeOnly → xatlas UV → PaintEngine → PBR GLB`）实测，XNU 峰值 `2,735.69 MiB` |
| 111 | [111-iphone-offline-pipeline-e2e-20270102.md](111-iphone-offline-pipeline-e2e-20270102.md) | **首个 iPhone 16 Pro Max 纯 Swift 离线端到端 PBR GLB 实测**（`1,914.37 s`、XNU `2,412.60 MiB`、最小可用 `3,731.40 MiB`、双路径白模一致、`paint.glb` `2.32 MB`） |
| 112 | [112-iphone-model-package-and-cancel-20270102.md](112-iphone-model-package-and-cancel-20270102.md) | iPhone 真机捕获并修复 `ModelPackageManager` 3.16 GiB autorelease 尖峰（`→ 24.05 MiB`），及离线管线取消恢复三次白模一致实测 |
| 113 | [113-swift-runtime-migration-gate-audit-20270102.md](113-swift-runtime-migration-gate-audit-20270102.md) | 共享 Swift Runtime (`Hunyuan3DKit`) 生产迁移门槛矩阵审计（Issue #26 / Milestone #10，未切换默认入口） |
| 114 | [114-macos-python-vs-swift-benchmark-20270102.md](114-macos-python-vs-swift-benchmark-20270102.md) | M5 Pro 同参数 Python MLX vs Swift `Hunyuan3DKit` 对标（Python 快 `1.75×`，Swift MLX 峰值 `-72.7%~-82.3%`） |
| 115 | [115-iphone-duo-multi-device-validation-20270102.md](115-iphone-duo-multi-device-validation-20270102.md) | **`UGH iPhone Duo`（`iPhone19,4` · 12 GB）全栈验收**：`shape.glb` 与 M5 Pro `g17s` 逐字节一致、`paint_dino` `0.0` 一致、Offline E2E **`8m48s`（`3.63×` 快于 16 PM）** |
| 116 | [116-iphone-duo-metallib-shadow-fix-and-fp32-audit-20270102.md](116-iphone-duo-metallib-shadow-fix-and-fp32-audit-20270102.md) | **修复 `Resources/default.metallib` 遮蔽漏洞**：Duo 双样本 **11/27 条件输入（`RoPE`/`model_input`/`paint_dino`/`paint_text`）全部 `0.000e+00` 逐位一致**，Robot `up_1_2_0..up_3_2_0` 降 `2.1×–5.2×`；FP32 微探针证实 `applegpu_g19p` 启用 NAX+TF32 并与 `g17s` 存在芯片级舍入差 |
| 117 | [117-ipad-air-m4-multi-device-validation-20270102.md](117-ipad-air-m4-multi-device-validation-20270102.md) | **`iPad Air 11-inch (M4)`（`iPad16,8` · 12 GB · iPadOS `26.3`）全栈验收**：**`148/148` 与 16 PM/`g16p` 逐位一致**、`shape.glb` `4/4` 逐字节一致、可用内存 **`9.61 GiB` 余量**、Offline E2E **`17m39s`（`1.81×` 快于 16 PM）**；集齐三台实体移动设备对照矩阵 |
| 118 | [118-macos-policy-regression-matrix-20270102.md](118-macos-policy-regression-matrix-20270102.md) | **macOS 五档执行策略全入口回归矩阵**（`shape-only`/`default`/`quality`/`low-memory`/`ultra`）：`shape.glb` `4/4` & `textured.glb` `3/3` 逐字节一致，`low-memory` Paint MLX **`-65.8%`**（`5,968.8 MiB`）且最快 |

## 实验资产目录

- [`experiments/apple-mobile-runtime/memory-profiling/`](../../../experiments/apple-mobile-runtime/memory-profiling/)：分阶段 Profiling 脚本与绘图工具。
- [`experiments/apple-mobile-runtime/quantization/`](../../../experiments/apple-mobile-runtime/quantization/)：优化对比微基准与 30 步量化评测脚本（含生成的 `shape_*.glb`）。
- [`experiments/apple-mobile-runtime/metal-poc/`](../../../experiments/apple-mobile-runtime/metal-poc/)：4 个零 OpenCV 算子的 iOS 17 arm64 `.o` 交叉编译产物。
- [`experiments/apple-mobile-runtime/memory-probe/`](../../../experiments/apple-mobile-runtime/memory-probe/)：真机 MemoryProbe 工程、Entitlements 和原始 JSONL。
- [`experiments/apple-mobile-runtime/mlx-swift-poc/`](../../../experiments/apple-mobile-runtime/mlx-swift-poc/)：`Hunyuan3DKitPoC` `Package.swift` 骨架。
- [`experiments/apple-mobile-runtime/benchmark-results/`](../../../experiments/apple-mobile-runtime/benchmark-results/)：原始 JSON 报告与 PNG 图表。
- [`experiments/apple-mobile-runtime/round2-low-memory/`](../../../experiments/apple-mobile-runtime/round2-low-memory/)：第二轮 macOS 三图低内存对照脚本、日志、XNU 内存曲线与 GLB。
- [`experiments/apple-mobile-runtime/metal-poc/round2/`](../../../experiments/apple-mobile-runtime/metal-poc/round2/)：iOS 17 AOT Metal 编译产物和核验日志。
- [`experiments/apple-mobile-runtime/round2-quantization/`](../../../experiments/apple-mobile-runtime/round2-quantization/)：七类 Shape 的 21 份结果、八图 15 步 PBR 的 48 份结果与评审图。
- [`experiments/apple-mobile-runtime/model-bundle-v2/`](../../../experiments/apple-mobile-runtime/model-bundle-v2/)：只读离线转换、manifest 和包验证。
| 48 | [48-project-1-closeout-matrix-20261231.md](48-project-1-closeout-matrix-20261231.md) | Project #1 全局进度、Milestone 依赖与 closeout 门槛矩阵 |
| 49 | [49-paint-historical-build-blocked-20261231.md](49-paint-historical-build-blocked-20261231.md) | historical Swift BlockParity 构建探针阻塞边界 |
| 50 | [50-memoryprobe-budget-system-event-matrix-20261231.md](50-memoryprobe-budget-system-event-matrix-20261231.md) | MemoryProbe 单设备预算、回收、热状态与 Jetsam 系统事件边界矩阵 |
| 51 | [51-paint-transformer-step11-diagnostic-20270101.md](51-paint-transformer-step11-diagnostic-20270101.md) | current-source `step_11 / up_3_2_0` 内部诊断采集与证据边界 |
| 52 | [52-balanced-policy-closeout-20270101.md](52-balanced-policy-closeout-20270101.md) | Quality、Low Memory 与 Balanced/q8 策略收口与默认入口边界 |
| 53 | [53-ci-runner-recheck-20270101.md](53-ci-runner-recheck-20270101.md) | PR #89 required CI、Runner #17 可达性与 checkout 阻塞边界 |
| 54 | [54-paint-metaltoolchain-parity-gate-20270101.md](54-paint-metaltoolchain-parity-gate-20270101.md) | macOS/iPhoneOS MetalToolchain 与 BlockParity 双端编译门禁 |
| 55 | [55-paint-current-source-device-replay-20270101.md](55-paint-current-source-device-replay-20270101.md) | current-source iPhone 16 Pro Max 回放、结构验收与 strict dense parity 边界 |
| 56 | [56-paint-baseline-checkpoint-audit-20270101.md](56-paint-baseline-checkpoint-audit-20270101.md) | 历史 Swift/current dense 的 model_input、DINO、up_3_2_0 与 guided_11 最小对照及边界 |
| 57 | [57-project-1-status-refresh-20270101.md](57-project-1-status-refresh-20270101.md) | Project #1 实时 API 状态、整体完成率与 close 可能性 |
| 58 | [58-paint-mobile-series-20270101.md](58-paint-mobile-series-20270101.md) | iPhone 16 Pro Max 同进程三轮 Paint series、释放和持续热状态 |
| 59 | [59-paint-baseline-operator-audit-20270101.md](59-paint-baseline-operator-audit-20270101.md) | 历史 dense baseline 的 operator-level 可比性审计与阻塞边界 |
| 60 | [60-memoryprobe-jetsam-followup-20270101.md](60-memoryprobe-jetsam-followup-20270101.md) | 受控 Jetsam probe、Memory Warning 与系统事件归因边界 |
| 61 | [61-memoryprobe-jetsam-readback-20270101.md](61-memoryprobe-jetsam-readback-20270101.md) | 最新真实设备 Jetsam 报告回读与归因边界 |
| 62 | [62-ci-macos-pause-and-runner-recovery-20270101.md](62-ci-macos-pause-and-runner-recovery-20270101.md) | macOS CI 暂停、Ubuntu scope-only 门禁与 self-hosted runner 恢复条件 |
