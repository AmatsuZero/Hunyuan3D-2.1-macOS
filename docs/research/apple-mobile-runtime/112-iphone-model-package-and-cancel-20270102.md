# 112 · iPhone 16 Pro Max 模型包 3.16 GiB 流式哈希修复与离线管线取消恢复实测

- 日期：2027-01-02
- 关联：[Issue #25](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/25) · [Issue #27](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/27) · [PR #155](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/pull/155)（`5359bc0`）
- 设备：`iPhone 16 Pro Max`（`00008140-0008703436D3001C`，`iPhone17,2`，8 GB RAM，iOS `27.3.1`，`minos 17.0`）
- 证据目录（本地归档）：`experiments/apple-mobile-runtime/evidence/issue25-27-ios-probes-E4A751E2-65C9-4C8A-9D5C-58741F3054B1/`（`SHA256SUMS` 9/9 OK）
- 机读摘要：[112-iphone-model-package-and-cancel-20270102.json](112-iphone-model-package-and-cancel-20270102.json)

## 1. `--probe-model-package`（Issue #27）：捕获并修复 3.16 GiB `NSData` autorelease 尖峰

首次在真机上对 `Documents/shape-assets/shape-dit-q8-blocks-only.safetensors`（`3,274,439,513 B`）运行 `ModelPackageManager.sha256Hex` 时，发现 `FileHandle.read(upToCount:)` 在 `Task.detached` 无 `autoreleasepool` 下累积 3,123 个 1 MiB autoreleased `NSData`，将进程 `physFootprintMiB` 推至 **`3,159.35 MiB`**（`compressedMiB = 2,822.50 MiB`）。改为单个复用 1 MiB `[UInt8]` 缓冲 + `Darwin.read`（处理 `EINTR`）后同机复验：

| 指标 | 修复前 (`C154D156`, `FileHandle.read`) | 修复后 (`93720B66`, `Darwin.read`) | 变化 |
|---|---:|---:|---|
| 峰值 `physFootprintMiB` | `3,159.35 MiB` | **`24.63 MiB`** | **`-3,134.72 MiB (-99.22%)`** |
| 结束 `physFootprintMiB` | `3,159.35 MiB` | **`24.05 MiB`** | **`-3,135.30 MiB (-99.24%)`** |
| 峰值 `compressedMiB` | `2,822.50 MiB` | **`0.00 MiB`** | **`-100%`** |
| 最低 `osProcAvailableMiB` | `2,984.65 MiB` | **`6,119.37 MiB`** | **`+3,134.72 MiB`** |
| 3.05 GiB SHA-256 耗时 | `2.419 s` (`1.35 GB/s`) | **`1.998 s` (`1.64 GB/s`)** | **`-17.4%`** |
| SHA-256 精确匹配 | `true` (`c69d3655...`) | **`true` (`c69d3655...`)** | 一致 |

- **Verified**：真机全项校验通过：`manifest_valid`、`territory_eu_blocked_us_allowed`、`disk_available_bytes=124.1 GB`、`disk_huge_rejected`、`corrupt_part_rejected_v1_preserved`、`atomic_upgrade_and_rollback_ok`、`symlink_rejected`、`real_dit_bytes_match`、`real_dit_sha256_match`。

## 2. `--probe-offline-pipeline-cancel`（Issue #25）：协作取消与白模保留

- Run UUID：`20E15765-E033-4BA5-A905-52B47611DAB3`（在 `uv_unwrap_end` 注入 `ShapeAlphaStop.request(.userCancelled, injected: true)`）
- **Verified**：
  - 回执：`status: "stopped"`, `reason: "userCancelled"`, `elapsedSeconds: 796.16 s`
  - 资源：峰值 XNU `747.46 MiB`、MLX `1,169.03 MiB`、最低可用 `5,396.54 MiB`、零内存告警、`released_cache_bytes = 0`、热状态 `nominal → fair → serious`
  - 产物：水密白模 `shape.glb`（`141,528 B`, `3,919v / 7,818f`, `watertight=True`, `winding_consistent=True`, `finite=True`）**与 PR #154 的 `stop` (`D60667B8`) 及 `full` (`0166151C`) 三次运行逐字节完全一致**（SHA-256 `ae2fbb2780c4de4453cde607ed7abc1e39ff44953c41be33558fd1efecd44e69`）；`paint.glb` 不存在。

## 3. 边界

- **Blocked**：#27 仍需真实网络断点续传演练与 `EU`/`GB`/`KR` 法务/许可审核；#25 多设备档位仍受 #15 / #16 实体硬件缺失限制。
