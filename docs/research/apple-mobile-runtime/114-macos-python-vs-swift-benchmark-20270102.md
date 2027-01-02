# 114 · macOS M5 Pro Python MLX vs Swift `Hunyuan3DKit` 同参数时延与内存对标

- 日期：2027-01-02
- 关联：[Issue #26](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/26) · [Milestone #10](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/milestone/10) · [研究 #110](110-swift-offline-pipeline-e2e-20270102.md) · [研究 #113](113-swift-runtime-migration-gate-audit-20270102.md)
- 平台：Apple M5 Pro (`applegpu_g17s`, 48 GiB)，同输入 Aloe `foreground.png`、`shape-steps=15`, `octree-resolution=32`, `seed=42`, `paint-steps=15`, `cache_limit_mib=64`
- 证据目录（本地归档）：`experiments/apple-mobile-runtime/evidence/issue26-mac-py-vs-swift-FC85395A-BF48-405B-98CF-ED043C9192A8`（`SHA256SUMS` 2/2 OK）
- 机读摘要：[114-macos-python-vs-swift-benchmark-20270102.json](114-macos-python-vs-swift-benchmark-20270102.json)

## 1. 对标结果（`Verified`）

| 指标 | Python MLX (`low-memory`, FP16 DiT) | Swift `Hunyuan3DKit` (研究 #110, q8 DiT) | 差异 |
|---|---:|---:|---|
| Shape 阶段耗时 | **`30.74 s`** | `46.37 s`（含 `xatlas` UV） | Python **1.51× 更快** |
| Paint 阶段耗时 | **`69.62 s`**（不含渲染/烘焙/导出） | `~129.57 s`（含烘焙/导出） | Python **1.86× 更快** |
| 总耗时 | **`100.42 s`** | `175.94 s` | Python **1.75× 更快** |
| Shape 峰值 MLX | `7,026.12 MiB` | **`1,245.85 MiB`** | Swift **`-82.3%`（5.64× 更低）** |
| Paint 峰值 MLX | `9,251.23 MiB` | **`2,526.71 MiB`** | Swift **`-72.7%`（3.66× 更低）** |
| 进程峰值（RSS / XNU） | `6,331.61 MiB` (RSS) | **`2,735.69 MiB` (XNU footprint)** | Swift **`-56.8%`（2.31× 更低）** |
| 释放后 `mlxCacheBytes` | `0` | `0` | 均干净 |
| `shape.glb` 水密性 | `true` (`2,523v / 5,046f`) | `true` (`3,954v / 7,892f`) | 均水密 |

## 2. 口径说明

- **Documented**：Python MLX 基准运行于 `staged_loading=True`、FP16 Shape DiT、6 张合成占位 normal/position map，且不含 UV 展开与 PBR 烘焙/导出；因此 `100.42 s` 为 Python 全流程时延下界。Swift 端为完整离线端到端 PBR GLB（含 `xatlas`、烘焙与导出，使用 `shape-dit-q8-blocks-only.safetensors`）。

## 3. 决策建议

- **Verified**：在 48 GiB M5 Pro 上，**Python MLX 仍显著更快（约 1.75×）**，因此**继续保留 Python MLX 为 macOS 默认入口**。
- **Verified**：Swift `Hunyuan3DKit` 的核心优势是**极低峰值内存（MLX `-72.7% ~ -82.3%`）**，已支撑 8 GB iPhone 16 Pro Max 独立端到端生成（研究 #111：`2,412.60 MiB` XNU 峰值、`3,731.40 MiB` 余量）。
- **Blocked**：是否切换 macOS 默认入口仍受 #13 决策、#15/#16 多设备边界及 #27 网络续传/地域合规审核约束。
