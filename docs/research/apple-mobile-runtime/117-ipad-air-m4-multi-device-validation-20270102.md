# 研究 #117：`iPad Air 11-inch (M4)`（`iPad16,8` · 12 GB · iPadOS `26.3`）全栈真机验收与三端对照矩阵（2027-01-02）

## 摘要

- **Verified**：基于 `origin/main` `e13cd22674c7e06820fd6f0cc2b50637d3b86bc4`（已合入 PR #160 `Resources/default.metallib` 遮蔽修复，干净二进制 `003764f8...`，MLX `34acf289...`，Paint `7b9d4e59...`），在第三台实体设备 **`iPad Ugreen App`（`iPad Air 11-inch (M4)`，`iPad16,8`，`J707AP`，`arm64e`，iPadOS `26.3` `23D8128`，`11,869.27 MiB` RAM，Metal 工作集 `8,192.02 MiB`，初始 `osProcAvailableMiB 12,271.09 MiB`）** 完成全栈验收（`SUITE_ID=690FE99B-6624-4088-97BE-62FC00506CBD`，`SHA256SUMS` **22/22 OK**，全程零内存告警、`compressed=0`、`final_mlx_cache_bytes=0`）。
- **Verified（`148/148` 逐位一致）**：`iPad Air 11-inch (M4)` 属于**非 NAX** 架构家族。**Aloe**（`E096B65F`，`621.78 s`）与 **Robot**（`E60A91F8`，`603.18 s`）均与 `iPhone 16 Pro Max` PR #147（以及未修改默认 `applegpu_g16p` Python MLX）实现 **`27/27 conditions + 47/47 trajectory = 74/74`（合计 `148/148`）`0.00000000` 逐位一致**，Aloe `quality-v2` `passed: true`。
- **Verified（Offline E2E 跨设备 `4/4` 逐字节一致）**：完整离线端到端（`850A5CC4`）耗时 **`1,058.57 s`（`17m39s`，`1.81×` 快于 16 PM）**，峰值 `2,445.39 MiB` / 最低可用 **`9,842.61 MiB`（`9.61 GiB` 余量）**；水密白模 **`shape.glb`（`ae2fbb2780c4...`）与 iPhone 16 PM 三次运行逐字节完全一致（`4/4`）**；UV 图集同为 `183 charts` / `1104×1160`；成品 `paint.glb` `2,317,584 B`（`0d223ac1d30c...`，完整 UV + `baseColor` + `metallicRoughness`）。
- **边界声明**：本验证基于 **`iPad Air 11-inch (M4)`（12 GB）**，**`16 GiB iPad Pro` 实机未测**。

## 1. 全栈验收结果（`Verified`）

- 证据目录（本地唯一归档，`SHA256SUMS` **22/22 OK**）：`experiments/apple-mobile-runtime/evidence/ipad-air-m4-bringup-690FE99B-6624-4088-97BE-62FC00506CBD/`

| 探针 / 样本 | UUID | 状态 | 耗时 | XNU / MLX 峰值 MiB | 最低可用 MiB | 热状态 | 对齐结果 |
|---|---|---|---:|---:|---:|---|---|
| `--probe-model-package` | `6C29D3CD` | `success` | `1.95 s`（3.05 GiB 哈希 **`1.909 s`**） | — | — | `nominal` | 全部检查 `true`（可用磁盘 `215.99 GB`） |
| Paint **Aloe** | `E096B65F` | `success` | **`621.78 s`** | `2,513.34 / 2,341.55` | **`9,773.53`** | `nominal → fair` | **`27/27 + 47/47 = 0.00000000` EXACT** vs 16 PM (`g16p`)；`quality-v2 passed: true` |
| Paint **Robot** | `E60A91F8` | `success` | **`603.18 s`** | `2,601.63 / 2,341.55` | **`9,685.45`** | `fair → serious` | **`27/27 + 47/47 = 0.00000000` EXACT** vs 16 PM (`g16p`)；`worst_view_ssim 0.996616` |
| **Offline E2E** | `850A5CC4` | `success` | **`1,058.57 s`** | `2,445.39 / 2,341.55` | **`9,842.61`** | `serious` | `shape.glb` `ae2fbb2780c4...`（与 16 PM **逐字节一致**），`183` charts `1104×1160`，`paint.glb` `2,317,584 B` |

> 说明：`--probe-mlx` 实测 `mlxCacheBytes = 0`、`mlxActiveBytes = 0`；`--probe-rasterizer-fixture` 报 `rasterizer_library_not_found` 仅因包内未放置遗留 `Resources/rasterizer-ios.metallib`，`PaintEngine` 使用已验证的根目录 `default.metallib`（`7b9d4e59...`）。

## 2. 三台实体移动端 + M5 Pro 横向对照矩阵（`Verified`）

| 维度 | `iPhone 16 Pro Max`（PR #147/#154） | `UGH iPhone Duo`（PR #159/#160） | **`iPad Air 11-inch (M4)`（PR #161）** | `Apple M5 Pro`（PR #151） |
|---|---|---|---|---|
| 机型 / OS | `iPhone17,2` / iOS `27.3.1` | `iPhone19,4` / iOS `27.2.1` | **`iPad16,8` / iPadOS `26.3`** | Mac / macOS |
| GPU 架构家族 | 非 NAX（`applegpu_g16p`） | NAX（`applegpu_g19p`） | **非 NAX（与 `g16p` 逐位一致）** | NAX（`applegpu_g17s`） |
| 物理内存 / 初始可用 | ~`7,639` / ~`6,130 MiB` | `11,570` / ~`6,130 MiB` | **`11,869` / `12,271 MiB`** | `48 GiB` |
| Paint Aloe 耗时 | `1,044.77 s` | **`274.38 s`**（`nominal`） | **`621.78 s`**（`nominal → fair`） | — |
| Paint Robot 耗时 | `1,048.20 s` | **`292.62 s`**（`nominal`） | **`603.18 s`**（`fair → serious`） | — |
| Offline E2E 耗时 | `1,914.37 s` | **`528.15 s`** | **`1,058.57 s`** | `175.94 s` |
| Offline E2E XNU 峰值 / 最低可用 | `2,412.60` / `3,731.40 MiB` | `2,573.13` / `3,570.87 MiB` | **`2,445.39` / `9,842.61 MiB`** | `2,735.69 MiB` / — |
| `shape.glb` SHA 前缀 | `ae2fbb2780c4`（3/3 一致） | `151a22c7a8c3`（vs M5 Pro 一致） | **`ae2fbb2780c4`（与 16 PM 一致）** | `151a22c7a8c3` |
| 3.05 GiB SHA-256 | `1.998 s`（`1.64 GB/s`） | **`1.130 s`（`2.90 GB/s`）** | **`1.909 s`（`1.71 GB/s`）** | — |
| 内存告警 / 压缩 / 结束缓存 | `false` / `0` / `0` | `false` / `0` / `0` | **`false` / `0` / `0`** | `false` / — / `0` |

## 3. 对 Issue #16 / #19 / #25 / #31 的贡献

- **Issue #16（实体 iPad）**：完成 `iPad Air 11-inch (M4)`（12 GB，iPadOS `26.3`）双样本 `148/148` 逐位一致与完整离线 E2E 验收；`16 GiB iPad Pro` 未测边界明确留存。
- **Issue #19（多设备内存 / Jetsam 归因）**：首次集齐 **3 台实体设备、2 个操作系统（iOS + iPadOS）**——特别证实 iPadOS 对 12 GB 设备授予 **`12,271 MiB` `osProcAvailableMiB`**（约为同为 12 GB iPhone Duo `~6,130 MiB` 的 **2 倍**），Offline E2E 最低可用内存余量高达 **`9.61 GiB`**，零压缩、零告警。
- **Issue #25（离线端到端）**：完成 **M5 Pro + iPhone 16 PM + UGH iPhone Duo + iPad Air (M4)** 四端全量通过。
- **Issue #31（多设备热状态 / 耗时）**：三台移动设备横向耗时与热状态曲线已完整归档（NAX `Duo` 比 `iPad Air M4` 快 ~`2.0×–2.3×`，比 `16 PM` 快 ~`3.6×–3.8×`；`iPad Air M4` 比 `16 PM` 快 ~`1.7×–1.8×`）。
