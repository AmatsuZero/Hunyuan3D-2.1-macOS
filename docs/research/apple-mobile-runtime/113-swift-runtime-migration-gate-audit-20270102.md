# 113 · 共享 Swift Runtime (`Hunyuan3DKit`) 生产迁移门槛审计

- 日期：2027-01-02
- 关联：[Issue #26](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/26) · [Milestone #10](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/milestone/10)
- 状态：**未迁移 macOS 默认入口**（Python/MLX 默认入口、`q8` opt-in、iOS `17.0` 下限保持不变）

## 1. 迁移门槛矩阵（全部引用已合入 PR 与实测研究）

| 维度 | 门槛要求 | 当前证据 | 状态 |
|---|---|---|---|
| **数值一致性（Paint）** | 同 GPU 架构下与未修改 Python MLX 逐张量对齐 | PR #145/#147（[研究 #108](108-paint-pr145-unmodified-148of148-20270102.md)）：iPhone 16 PM 对未修改 `g16p` Python **`148/148` 逐位一致（`0.00000000`）** | `Verified` |
| **跨架构口径（NAX vs non-NAX）** | 决定非 NAX 设备相对 `applegpu_g17s` 的验收策略 | 纯 NAX (`g17s`) vs 非 NAX (`g16p`) 同口径 `eps=1e-6` 为 Aloe `67/75` / Robot `55/75`；待维护者确认 #13 验收口径 | `Blocked` |
| **macOS 内存与回归** | 默认入口零回归、低内存策略有效 | PR #146/#148（[研究 #109](109-macos-staged-loading-parity-20270102.md)）：`low-memory` 峰值 `11,428.16 → 5,971.46 MiB`（`-47.7%`）、逐位一致；全仓单测 `243/245 OK` | `Verified` |
| **端到端离线管线（M5 Pro）** | 纯 Swift `ShapeOnly → xatlas → Paint → PBR GLB` | PR #149–#151（[研究 #110](110-swift-offline-pipeline-e2e-20270102.md)）：`175.94 s`，XNU 峰值 `2,735.69 MiB` / MLX `2,526.71 MiB`，`released_cache_bytes=0` | `Verified` |
| **端到端离线管线（iPhone 16 PM）** | 8 GB 实体机双路径 + 取消恢复 + 白模一致 | PR #152/#154/#155（[研究 #111](111-iphone-offline-pipeline-e2e-20270102.md)、[研究 #112](112-iphone-model-package-and-cancel-20270102.md)）：完整端到端 `1,914.37 s`，XNU `2,412.60 MiB`，最低可用 `3,731.40 MiB`；三次运行 `shape.glb` 逐字节一致（`ae2fbb27...`）；取消恢复 `stopped/userCancelled` 且缓存 `0` | `Verified` |
| **模型包校验与回滚** | 空间准入、地域拦截、流式 SHA-256、原子替换/回滚 | PR #153/#155（[研究 #112](112-iphone-model-package-and-cancel-20270102.md)）：真机修复 3.16 GiB autorelease 尖峰至 **`24.05 MiB`（`compressed=0`）**，3.05 GiB 哈希耗时 `1.998 s`；全项真机通过 | `Verified` |
| **macOS Swift vs Python 同参数时延** | 完整 `Shape + Paint` 同参数速度对标 | 尚未完成 macOS 上 15+ 步完整 `Shape + Paint` 同参数延迟矩阵（Python 仍为参考基准） | `Blocked` |
| **多设备持续稳定性 & 分发合规** | iPhone 17 PM / iPad Jetsam、网络续传、`EU`/`GB`/`KR` 法务 | 受 #15 / #16 硬件缺失及 #27 法律/网络续传阻塞 | `Blocked` |

## 2. 结论

- **Verified**：在已测硬件（M5 Pro + iPhone 16 Pro Max）上，`Hunyuan3DKit` 共享核心已完成**数值零缺陷、纯 Swift 端到端 PBR GLB、取消恢复、零泄漏流式校验与原子回滚**的全部技术闭环。
- **Blocked**：**当前不满足切换 macOS 默认入口的条件**，必须先完成：（1）#13 维护者验收口径决策；（2）macOS 同参数 Swift vs Python 完整时延对照；（3）#15 / #16 多设备边界与 #27 网络续传/地域合规审核。默认 Python/MLX 入口继续作为回退与参考基准保留。
