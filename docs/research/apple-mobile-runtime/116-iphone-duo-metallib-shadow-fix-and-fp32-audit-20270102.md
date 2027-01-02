# 研究 #116：`Resources/default.metallib` 遮蔽漏洞根因修复与 `UGH iPhone Duo`（`applegpu_g19p`）FP32 算子审计（2027-01-02）

## 摘要

- **Verified（根因 #1 已定位并修复）**：在 [研究 #115](115-iphone-duo-multi-device-validation-20270102.md)（PR #159）中，`UGH iPhone Duo`（`iPhone19,4`，`Apple A20 Pro GPU`，`applegpu_g19p`，iOS `27.2.1`）的 `RoPE`（`cos_24576` max `1.526e-05`）与 `model_input`（`ch 4..11` max `0.1177`–`0.1650`）偏离 M5 Pro `applegpu_g17s`。根因是本地未跟踪（`.gitignore` 忽略）的遗留文件 `Hunyuan3DKit/Sources/Hunyuan3DKit/Resources/default.metallib`（SHA-256 `42dc507a...`，`4,778,563 B`，`air64_v26-apple-macosx14.0.0`，`air.compile.fast_math_enable` / `air.fast_pow.f32`）被 SwiftPM `.copy("Resources")` 打入 `Hunyuan3DKit_Hunyuan3DKit.bundle/Resources/default.metallib`，而 `loadPaintKernelLibrary(device:)` 的 `Bundle.module.url(forResource: "default", withExtension: "metallib")` 在扁平 iOS Bundle 上优先命中 `Resources/`，**静默遮蔽**了打包脚本写入根目录的 `-fno-fast-math` AOT 库（`7b9d4e59...`，`air64_v26-apple-ios17.0.0`，`air.pow.f32`）。
- **Verified（干净包双样本验证）**：在无 `Resources/default.metallib` 的干净 `origin/main` worktree 上重建 `MemoryProbe.app`（`SUITE_ID=EA9390F2-F0D9-45B7-A787-5A37933CAE2D`，`SHA256SUMS` 15/15 OK），复跑 Aloe（`73ABEE77-5C35-4042-9F77-BC362E52AF8C`，`274.38 s`）与 Robot（`97A8AD59-55E4-4D65-9396-20534010A14F`，`292.62 s`），**全部 11 项条件输入在双样本上与 M5 Pro `applegpu_g17s` 达到 `0.000e+00` 逐位一致**，Robot 的 `up_1_2_0..up_3_2_0` 误差骤降 **2.1×–5.2×**。
- **Verified（剩余 `ReferenceUNet` / `InnerUNet` 差异归因）**：即使 11 项条件输入全部逐位一致，FP32 `ReferenceUNet`（从首个块 `down_0_0_0` 起）与 FP16 `InnerUNet` 仍与 M5 Pro `applegpu_g17s` 存在差异。FP32 算子微探针证实 `mlx-swift 0.33.1` 在 `applegpu_g19p` 上启用了 NAX（`gen=19 >= 18`，`iOS 27.2.1 >= 26.2`）与默认 `MLX_ENABLE_TF32=1`，且与 `g17s` 存在真实芯片级 FP32/FP16 舍入差（不弱化 `#15` 严格的 `0.01 NRMSE` 门槛）。

## 1. 根因证据链（`Verified`）

| 证据项 | PR #159 归档包（受污染） | 干净包 `EA9390F2`（无 `Resources/default.metallib`） | 16 PM PR #147 归档包 |
|---|---|---|---|
| `.../default.metallib`（根目录） | `7b9d4e59...`（`ios17.0.0`, `fast_math_disable`, `air.pow.f32`） | `7b9d4e59...`（同左） | `7b9d4e59...`（同左） |
| `.../Resources/default.metallib` | **`42dc507a...`（`macosx14.0.0`, `fast_math_enable`, `air.fast_pow.f32`）** | **不存在** | **不存在** |
| `mlx-swift_Cmlx.bundle/default.metallib` | `34acf289...` | `34acf289...` | `34acf289...` |
| `cos_24576[0, 751, 4]`（`coord=401, i=2`） | `-0.0009604492 (0xba7bc6a7)`（吻合 `fast_pow`） | **`-0.0009757079 (0xba7fc6a6)`（吻合 `g17s` / `16PM`）** | `-0.0009757079 (0xba7fc6a6)` |

诊断 `--probe-duo-diag2` 在无 `Resources/default.metallib` 时于真机实测：`picked_rope[2] = 0x3e5c9d35`，`mlx_cos_401_fRope = -0.0009757079 (0xba7fc6a6)`，与 M5 Pro `g17s` 及 iPhone 16 PM 逐位一致；而 `PR #159` 中 `x[0..11]`、`y[0..11]`、`z[0..7]` 的所有差异通道（含 `z[2]==x[3]`、`z[4]==x[6]`）均吻合 `air.fast_pow.f32`。因 `NormPower`、`PaintConditionTensors` 与 `ReferenceGelu` 共用 `loadPaintKernelLibrary(device:)`，三者同时受到了污染。

## 2. 双样本复跑对照（vs M5 Pro `applegpu_g17s`，`Verified`）

- 证据目录（本地唯一归档，`SHA256SUMS` **15/15 OK**）：`experiments/apple-mobile-runtime/evidence/iphone-duo-clean-metallib-EA9390F2-F0D9-45B7-A787-5A37933CAE2D/`
- 二进制 SHA-256：`53ec3a5e467cc47baab459acae3d2e5fcf368de637030cf9ad284c5f9980a814`
- 遥测：Aloe `274.38 s`（`100% nominal`，XNU `2,568.19 MiB`，MLX `2,341.55 MiB`，min avail `3,575.81 MiB`，`compressed=0`，无告警，`final_mlx_cache_bytes=0`）；Robot `292.62 s`（`100% nominal`，XNU `2,568.00 MiB`，MLX `2,341.55 MiB`，min avail `3,576.00 MiB`，`compressed=0`，无告警，`final_mlx_cache_bytes=0`）。

### Aloe（`73ABEE77` vs PR #159 `3AF46F65`）

| 张量 | PR #159（受污染）max / NRMSE | 干净包 `EA9390F2` max / NRMSE | 变化 |
|---|---:|---:|---|
| `cos_384/1536/6144/24576` | max `1.526e-05` | **`0.000e+00` EXACT** | 完全修复 |
| `sin_384/1536/6144/24576` | max `1.526e-05` | **`0.000e+00` EXACT** | 完全修复 |
| `model_input`（`ch 0..11`） | `0.1177` / `0.00124` | **`0.000e+00` EXACT** | 完全修复 |
| `paint_dino` / `paint_text` | EXACT | **EXACT** | 保持 |
| `down_0_0_0` / `down_0_1_0` | `0.0961` / `0.00597` · `0.1904` / `0.00846` | **`0.0435` / `0.00478` · `0.0427` / `0.00535`** | 明显收敛 |
| `up_2_0_0` | `2.050` / `0.03603` | **`1.823` / `0.03008`** | 仍有硬件差 |
| 轨迹 `<= 0.01 NRMSE` | `41/47`（`guided_10=0.010025`, `latent_14=0.008079`） | **`41/47`（`guided_10=0.009853`, `latent_14=0.007642`）** | 持平于 `g17s vs g16p` (`0.0076415`) |

### Robot（`97A8AD59` vs PR #159 `37DBD4A5`）

| 张量 | PR #159（受污染）max / NRMSE | 干净包 `EA9390F2` max / NRMSE | 变化 |
|---|---:|---:|---|
| `cos_*` / `sin_*`（8 项） | max `1.526e-05` | **`0.000e+00` EXACT** | 完全修复 |
| `model_input`（`ch 0..11`） | `0.1650` / `0.00141` | **`0.000e+00` EXACT** | 完全修复 |
| `paint_dino` / `paint_text` | EXACT | **EXACT** | 保持 |
| `down_0_0_0` / `down_0_1_0` | `0.0732` / `0.00670` · `0.0889` / `0.00807` | **`0.0370` / `0.00552` · `0.0457` / `0.00594`** | 明显收敛 |
| `up_1_2_0` | `0.5234` / `0.03086` | **`0.0410` / `0.00592`** | **`5.2×` 改善** |
| `up_2_0_0` | `0.9766` / `0.03605` | **`0.4980` / `0.01214`** | **`3.0×` 改善** |
| `up_2_1_0` / `up_2_2_0` | `0.02274` / `0.01696` | **`0.00826` / `0.00712`** | **`2.8×` / `2.4×` 改善** |
| `up_3_0_0` / `up_3_1_0` / `up_3_2_0` | `0.01347` / `0.01006` / `0.01199` | **`0.00634` / `0.00591` / `0.00723`** | 全部 `< 0.01` |
| 轨迹 `<= 0.01 NRMSE` | `30/47`（`latent_14=0.015847`） | **`28/47`（`guided_4=0.013245`, `latent_14=0.019760`）** | 仍超 `0.01` 门槛 |

## 3. FP32 算子微探针与源码审计（`Verified`）

- 在 `mlx-swift 0.33.1` 中，`is_nax_available()` 判定为 `gen >= (arch == 'p' ? 18 : 17)` 且 `iOS >= 26.2`，故 `applegpu_g19p`（`A20 Pro`，iOS `27.2.1`）启用了 NAX，`env::enable_tf32()` 默认为 `1`。
- 真机微探针（`--probe-duo-fp32`）对比 M5 Pro `g17s`（`mlx-python 0.32.4`，`TF32=1/0`、`g16p`、`g19p`）：
  - `f32_matmul_1024x320`：`DUO` `first8` **8/8 吻合 `TF32=1`（`-0.35622597`）**，偏离 `TF32=0`（`-0.35642210`）；但全量 `dsum=2.373e-02`、`dl2=1.124`。
  - `f32_sdpa`：`DUO` `first8[0]=0.83151633` 接近 `TF32=1`（`0.83151674`，`dsum=4.774e-04`），远低于 `TF32=0`（`dsum=1.596e-01`），但 `0/8` 逐位一致。
  - `f32_silu`（逐元素 `x * sigmoid(x)`）：相对 CPU IEEE-754 误差 `duo=1.85e-06`、`mac=2.33e-06`，`duo-mac=4.83e-07`（7/8 逐位一致）。
  - `f16_conv_64x64_64x64` / `f16_matmul_1024x320` / `f16_sdpa`：`first8` 均为 8/8 逐位一致，但全量仍存在小幅尾差（`dsum=7.11e-02 / 3.63e-02 / 1.72e-02`）。
- **结论边界**：上述发现排除了打包与 `fast_math` 遮蔽问题（已彻底修复）。剩余差异源自 `applegpu_g19p`（A20 Pro）与 `applegpu_g17s`（M5 Pro）之间的芯片级/架构级浮点实现差异，经 FP32 `ReferenceUNet` 与 15 步 FP16 CFG 放大。因此 **Issue #15 保持 Open**，不单方面放宽 `0.01 NRMSE` 门槛。

## 4. 代码修复

1. [Blocks.swift](../../../Hunyuan3DKit/Sources/Hunyuan3DKit/Blocks.swift)：`loadPaintKernelLibrary(device:)` 优先检查 `Bundle.module.bundleURL.appendingPathComponent("default.metallib")`，确保扁平 iOS Bundle 根目录的 `-fno-fast-math` AOT 库永不被遗留 `Resources/default.metallib` 遮蔽；macOS 仍正常回退到 `Bundle.module.url(forResource:withExtension:)`。
2. [prepare_paint_app.sh](../../../experiments/apple-mobile-runtime/memory-probe/prepare_paint_app.sh)：在写入根目录 `default.metallib` 前自动检测并删除残留的 `Resources/default.metallib`。
