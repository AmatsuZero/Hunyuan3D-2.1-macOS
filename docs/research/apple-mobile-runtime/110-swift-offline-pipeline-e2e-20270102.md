# `Hunyuan3DKit`：首个纯 Swift 离线端到端生成（`ShapeOnly → xatlas UV → PaintEngine → PBR GLB`）（2027-01-02）

**Verified**：在 PR #149（`488684f` · MIT `jpcy/xatlas` UV 展开）与 PR #150（`11423f2` · `OfflinePipeline.swift` 分阶段编排）之上，本阶段在 `BlockFixture/OfflinePipelineFixture.swift` 与 `BlockParity --offline-pipeline` 中接入真实宿主入口，并在 Apple M5 Pro（48 GiB）上完成**首个纯 Swift `Hunyuan3DKit` 前景 → 白模 → 持久化与释放 → MIT `xatlas` UV 展开 → 预算门禁 → `PaintEngine Quality` → PBR GLB** 实测。

## 1. 双模式实测结果（Aloe 前景 + `shape-steps=15`, `shape-resolution=32`, `shape-seed=42`）

| 测试模式 | 终态 | 耗时 s | XNU / MLX 峰值 MiB | 释放后 cache | `shape.glb` | `paint.glb` |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `--stop-before-paint` | `stopped_before_paint` (`insufficient_budget_before_paint`) | `46.37` | `1,316.24 / 1,245.85` | **`0`** | `3,954v / 7,892f`, watertight=`true`, winding=`true`, `142,832 B` (`151a22c7...`) | 不存在（按预算门禁安全停止） |
| 完整端到端 | **`completed`** | **`175.94`** | **`2,735.69 / 2,526.71`** | **`0`** | 与停止轮**逐字节一致** (`151a22c7...`) | **`5,520v / 7,892f`, UV=`true`, `baseColor=true`, `metallicRoughness=true`, `2,324,336 B`, `179` charts, `1081×1139`** |

- **Verified**：事件顺序严格符合阶段释放契约：
  - `--stop-before-paint`：`shape_start → shape_persisted → shape_released → uv_unwrap_start → uv_unwrap_end → paint_budget_checked → released`。
  - 完整端到端：`shape_start → shape_persisted → shape_released → uv_unwrap_start → uv_unwrap_end → paint_budget_checked → paint_start → paint_end → pbr_export_start → pbr_export_end → offline_pipeline_complete → released`。
- **Verified**：同进程串行跑完 `ShapeOnly`、`xatlas` 与 `PaintEngine Quality` 后，**XNU 物理峰值仅 `2,735.69 MiB`、MLX 峰值仅 `2,526.71 MiB`**，释放后 MLX cache 归 `0`。
- **Verified**：`Hunyuan3DKit/fixtures` 单测 **36/36 OK**；macOS SwiftPM 资源模式构建通过；证据清单 `SHA256SUMS` 6/6 回读校验通过。

## 2. 证据与后续门槛

- **Documented**：[完整指标与哈希 JSON](110-swift-offline-pipeline-e2e-20270102.json) · 本地证据 `experiments/apple-mobile-runtime/evidence/issue25-offline-e2e-C3BBACE9-ADDC-474B-BC50-42A4A86DCB77/`。
- **Documented**：注意 `paint.glb` 经 UV 接缝拆分顶点（`3,954 → 5,520`），`trimesh(..., process=False)` 下 `watertight=false` 为预期 UV-split 拓扑现象，原始几何绕序 `winding_consistent=true` 且白模 `shape.glb` `watertight=true`。
- **Blocked**：#25 仍需在 iPhone 16 Pro Max 真机宿主（`MemoryProbe`）完成连续生成、热状态、真实 `os_proc_available_memory()` 门禁与视觉评审；iPhone 17 Pro Max 与实体 iPad 仍缺硬件。q8 保持 opt-in，默认 macOS Python/MLX 入口和 iOS 17.0 下限不变。
