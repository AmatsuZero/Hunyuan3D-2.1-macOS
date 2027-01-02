# 115 · `UGH iPhone Duo`（`iPhone19,4` · 12 GB）多设备真机全栈验收

- 日期：2027-01-02
- 关联：[Issue #15](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/15) · [Issue #19](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/19) · [Issue #25](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/25) · [Issue #27](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/27) · [Issue #31](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/31)
- 设备：**`UGH iPhone Duo`**（UDID `00008160-000C1D591A28000A`，`iPhone19,4`，`V68AP`，`arm64e.x1`，6 cores，256 GB，iOS `27.2.1` `24B91034`）
- 候选包：binary `334e6deb...`，保留 study #79 MLX `34acf289...` 与 PR #141 Paint `7b9d4e59...`，个人团队 `TCU9L9SQC4` 自动签名（带 `increased-memory-limit`）
- 证据目录（本地归档）：`experiments/apple-mobile-runtime/evidence/iphone-duo-bringup-6F68C0D2-CE66-4463-A080-1D580BCDFF02/`（`SHA256SUMS` 15/15 OK）
- 机读摘要：[115-iphone-duo-multi-device-validation-20270102.json](115-iphone-duo-multi-device-validation-20270102.json)

## 1. 实测硬件与配额（vs iPhone 16 Pro Max）

| 指标 | iPhone 16 Pro Max (`iPhone17,2`) | `UGH iPhone Duo` (`iPhone19,4`) | 变化 |
|---|---:|---:|---|
| 物理内存 `physicalMemoryMiB` | `7,621.91 MiB` (8 GB) | **`11,570.03 MiB` (12 GB)** | **`+51.8%`** |
| Metal 推荐工作集 | `5,461.34 MiB` (5.33 GiB) | **`8,192.02 MiB` (8.00 GiB)** | **`+50.0%`** |
| 启动可用预算 `osProcAvailableMiB` | `6,121.97 MiB` | **`6,129.87 MiB`** | 均受 ~`6,144 MiB` 初始配额限制 |
| 3.05 GiB 流式 SHA-256 | `1.998 s` (`1.64 GB/s`) | **`1.130 s` (`2.90 GB/s`)** | **`+76.8%` 更快** |
| Paint Aloe 耗时 | `1,057.54 s` (`17m38s`) | **`313.55 s` (`5m14s`, 全程 `nominal`)** | **`3.37×` 更快** |
| Paint Robot 耗时 | `1,059.70 s` (`17m40s`) | **`268.54 s` (`4m29s`)** | **`3.95×` 更快** |
| Offline E2E Shape 耗时 | `846.51 s` (`14m07s`) | **`194.29 s` (`3m14s`)** | **`4.36×` 更快** |
| Offline E2E 总耗时 | `1,914.37 s` (`31m54s`) | **`528.15 s` (`8m48s`)** | **`3.63×` 更快** |
| Offline E2E `xatlas` / 导出 | `0.29 s` / `0.10 s` | **`0.23 s` / `0.08 s`** | 均毫秒级 |

## 2. 四项全栈验收结果（`Verified`）

- **`--probe-mlx` & `--probe-rasterizer-fixture`**：释放后 `mlxCacheBytes = 0`，`rasterizer_fixture_passed`（`maxBarycentricError = 0`）。
- **`--probe-model-package`（`7DA4052F` · #27）**：可用存储 `207.3 GB`；3.05 GiB `shape-dit-q8-blocks-only.safetensors` 流式 SHA-256 耗时 **`1.130 s`（`2.90 GB/s`）**，峰值 `physFootprintMiB = 23.81 MiB`，`compressedMiB = 0`；manifest、`EU`/`US` 地域、`1.5×` 空间准入、损坏 `.part` 保护、原子升级/回滚、符号链接拒绝全部 `true`。
- **`--probe-paint-engine` Aloe（`3AF46F65`）+ Robot（`37DBD4A5`）**：
  - 全部 `success/completed`，零内存告警，`released_cache_bytes = 0`；峰值 XNU `2,472.13` / `2,463.71 MiB`，MLX `2,341.55 MiB`，最低可用 `3,671.87` / `3,680.29 MiB`。
  - **两份 `paint.glb` 有效**（Aloe `2,332,888 B`、`5,512v / 7,916f`；Robot `3,387,388 B`、`7,730v / 11,846f`，均带 UV + `baseColor` + `metallicRoughness`），`coverage.u8` 与 16 PM **`iou = 1.0000000000`（`0/4,194,304`）**。
- **`--probe-offline-pipeline`（`7D6AC2F1` · #25）**：
  - `success/completed`，**`528.15 s`（`8m48s`）**，全程 `serious` 热状态但未达 `critical`；峰值 XNU **`2,573.13 MiB`**、MLX `2,341.55 MiB`、最低可用 **`3,570.87 MiB`**、`compressedMiB = 0`、零告警、`released_cache_bytes = 0`。
  - **跨设备逐字节一致**：`iPhone Duo` 产出的 **`shape.glb`（`142,832 B`, `3,954v / 7,892f`, watertight）与 Apple M5 Pro（`applegpu_g17s`, 研究 #110）逐字节完全一致（SHA-256 `151a22c7a8c3906fbf278719b715caf0c12a062bfe32f18c9305f8b99e74b378`）！**
  - `paint.glb`：`2,311,152 B`（`d883c389...`），`5,523v / 7,892f`，`has_uv=true`，内嵌 `baseColor` + `metallicRoughness`，`184` charts，`1122×1126`。

## 3. 架构发现：NAX 家族确认与第三端数值差异

- **Verified（NAX 确认）**：`paint_dino`（1.1B DINOv2-Giant）在 Aloe 与 Robot 上均与 **M5 Pro `applegpu_g17s`（NAX）`0 / 3,158,016`（`0.00000000`）逐位一致**（相对 `g16p` 差 `0.011234`），且整个 `ShapeOnly`（DINOv2-L + q8 DiT + VAE Decoder）产出的 `shape.glb` 与 M5 Pro `g17s` **逐字节完全一致（`151a22c7...`）**！
- **Blocked（待单独隔离）**：`PaintReferenceUNet` / `RoPE` / `PaintVAEEncoder` 仍与 M5 Pro `g17s` 有跨端差异（`cos_24576`/`sin_24576` 最大差 `1.53e-5`、`model_input` `0.001238`、`up_2_0_0` `0.0360`；轨迹 Aloe `41/47` / `latent_14 = 0.008079` 过门槛、Robot `30/47` / `latent_14 = 0.015847`）。推测为 `iPhone19,4`（iOS `27.2.1`）的 `Conv2d` / `cos`/`sin` / `PaintReferenceUNet` GPU 调度差异，**暂不关闭 #15**，也不擅自放宽 NAX 门槛。
