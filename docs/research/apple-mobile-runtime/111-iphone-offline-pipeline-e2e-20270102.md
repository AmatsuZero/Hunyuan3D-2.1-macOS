# 111 · iPhone 16 Pro Max 首个纯 Swift 离线端到端 PBR GLB 实测

- 日期：2027-01-02
- 关联：[Issue #25](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/25) · [Milestone #9](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/milestone/9) · [PR #152](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/pull/152)（`302c955`）
- 设备：`iPhone 16 Pro Max`（`00008140-0008703436D3001C`，`iPhone17,2`，8 GB RAM，iOS `27.3.1`，`minos 17.0`）
- 候选包：
  - Binary SHA-256：`c84303f089604ed0a34d8d0c92018455d5363b727d4e0cdac37853a76d5f1673`
  - MLX metallib（study #79 `-fno-fast-math`）：`34acf28976468aab11688f672c22001e94331645a5b84060ee68e1ff1ce497ba`
  - Paint metallib（PR #141 `-fno-fast-math`）：`7b9d4e591ff87b766397acf3d8e3807ab2d3168760330d78bef15ab8cb7d2801`
  - Bundle ID：`org.hunyuan3d.experiments.MemoryProbe.personal`
- 证据目录（本地归档）：`experiments/apple-mobile-runtime/evidence/issue25-ios-offline-e2e-AB6729CF-D7BE-4570-8CBD-B359BE7BF689/`（`SHA256SUMS` 12/12 OK）
- 机读摘要：[111-iphone-offline-pipeline-e2e-20270102.json](111-iphone-offline-pipeline-e2e-20270102.json)

## 1. 结论

- **Verified**：在实体 iPhone 16 Pro Max 上首次完成纯 Swift `Hunyuan3DKit` 离线端到端管线（`foreground.png` + `512×512 RGB8` → `ShapeOnly` → `shape.glb` → 阶段释放 → MIT `xatlas` UV 展开 → 预算门禁 → `PaintEngine` → 内嵌 PBR 纹理 `paint.glb`），零 Python / 零 Torch / 零云端依赖。
- **Verified**：全流程峰值物理内存仅 **`2,412.60 MiB`**（`mlxPeakBytes = 2,341.55 MiB`），最低可用预算 **`3,731.40 MiB`**（`3.64 GiB` 安全余量），零内存告警，释放后 `mlxCacheBytes = 0`，未触发 `critical` 热状态。
- **Verified**：`--probe-offline-pipeline-stop` 与完整端到端 `--probe-offline-pipeline` 产出的水密白模 `shape.glb` **逐字节完全一致**（SHA-256 `ae2fbb2780c4de4453cde607ed7abc1e39ff44953c41be33558fd1efecd44e69`）。

## 2. 双模式对照

| 指标 | `--probe-offline-pipeline-stop` (`D60667B8`) | `--probe-offline-pipeline` (`0166151C`) |
|---|---:|---:|
| 回执状态 / 原因 | `success` / `stopped_before_paint` | `success` / `completed` |
| 总耗时 | `746.93 s` (`12m27s`) | `1,914.37 s` (`31m54s`) |
| Shape 阶段耗时 | `746.62 s` | `846.51 s` (`+13.4%`，全程 `serious`) |
| `xatlas` UV 展开耗时 | `0.30 s` | `0.29 s` |
| Paint 阶段耗时 | 门禁跳过 | `1,067.46 s` (`17m47s`) |
| PBR GLB 导出耗时 | — | `0.10 s` |
| XNU 峰值 `physFootprintMiB` | **`747.94 MiB`** | **`2,412.60 MiB`** |
| MLX 峰值 `mlxPeakBytes` | `1,169.03 MiB` | `2,341.55 MiB` |
| 最低 `osProcAvailableMiB` | **`5,396.06 MiB`** | **`3,731.40 MiB`** |
| `uv_unwrap_end` 时可用预算 | `6,075.76 MiB` (`phys 68.24 MiB`) | `6,076.73 MiB` (`phys 67.27 MiB`) |
| 内存告警 | `false` | `false` |
| `released_cache_bytes` | `0` | `0` |
| 热状态分布 | `nominal` (`0–46s`) → `fair` (`47–462s`) → `serious` (`463–747s`) | 全程 `serious` (`0–1,914s`) |
| `shape.glb` | `141,528 B`, `3,919v / 7,818f`, watertight, `ae2fbb27...` | **完全一致** (`ae2fbb27...`) |
| `paint.glb` | 不存在（符合门禁） | `2,315,776 B`, `5,471v / 7,818f`, `has_uv=true`, `baseColor=true`, `metallicRoughness=true`, `183` charts, `1104×1160`, `8caa9b55...` |

## 3. 与 M5 Pro 纯 Swift 端到端（研究 #110）对比

| 指标 | M5 Pro (`g17s`, 研究 #110) | iPhone 16 Pro Max (`g16p`, 本文) |
|---|---:|---:|
| 完整耗时 | `175.94 s` | `1,914.37 s`（全程 `serious`） |
| XNU 峰值 `physFootprintMiB` | `2,735.69 MiB` | `2,412.60 MiB` |
| MLX 峰值 | `2,526.71 MiB` | `2,341.55 MiB` |
| `shape.glb` 顶点数 / 面数 | `3,954v / 7,892f` (watertight) | `3,919v / 7,818f` (watertight) |
| `paint.glb` 图集 | `179` charts, `1081×1139` | `183` charts, `1104×1160` |
| 释放缓存 | `0` | `0` |

## 4. 热降频观测

- **Verified**：在 `stop` 轮次中，Shape DiT 单步耗时随热状态升至 `serious` 从 `36.47 s`（step 0, `nominal`）升至 `51.35 s`（step 14, `serious`，`+40.8%`）；`full` 轮次全程处于 `serious`，但**未触发 `critical`** 且稳定完成全部 15 步 Shape + 183 charts UV + 15 步 3 路 CFG Paint + PBR 导出。

## 5. 边界与后续

- **Verified**：`iPhone 16 Pro Max` 上的 #25 核心功能与内存门禁全部实测通过（含独立白模与完整 PBR GLB 双路径）。
- **Blocked**：#25 是否覆盖更多设备档位（如 iPhone 17 Pro Max / iPad）仍受 #15 / #16 实体硬件缺失限制；#13 仍等待维护者确认非 NAX 设备验收口径；`q8` 保持 opt-in，默认 macOS Python/MLX 入口和 iOS 17.0 下限不变。
