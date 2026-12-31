# Project #1 Status Refresh — 2027-01-01

## 结论

- **Verified**：GitHub Project #1 `Hunyuan3D Apple Runtime` 仍为 open，共 30 个条目。
- **Verified**：实时 Project API 计数为 **21 Done、3 In Progress、3 Blocked、3 Backlog**，按条目计数完成率为 **21/30 = 70%**。
- **Verified**：3 个 In Progress 是 #13、#24、#31；3 个 Blocked 是 #15、#16、#19；3 个 Backlog 是 #25、#26、#27。
- **Verified**：Milestone #8 仍为 open，24 个 issue closed、3 个 issue open；开放项是 #13、#15、#16。
- **Verified**：PR #94 仍为 open，required `build-kit` run `53041638492` 仍为 `QUEUED`，因此该阶段尚未合入。

## “整个 Project 是否有望 close”

- **Estimated**：有望完成，但当前不能承诺近期 close。Mac Paint、共享 Swift 核心、当前源码 iPhone 16 Pro Max 的结构/PBR/coverage/release 路径已经有验证证据，说明主干技术路径可行。
- **Blocked**：Project close 仍至少依赖 #13 的双样本严格 dense 质量门禁、#19 的系统事件归因与多设备资源边界、#24/#31 的策略与持续设备验收，以及 #25–#27 的普通图片生产链、生产迁移和模型分发范围。
- **Blocked**：#15/#16 需要 iPhone 17 Pro Max 和实体 iPad 的设备证据；当前环境没有可用的对应硬件，因此不能用模拟器或已有 iPhone 16 证据替代。
- **Documented**：关闭 Milestone #8 不等于关闭整个 Project #1，因为 Project #1 还包含 Milestone #9–#11 的后续生产范围。
- **Hypothesis**：若项目范围保持为全部 30 项，完成时间主要受硬件可用性、历史 dense drift 根因和 required CI runner 恢复影响，现有记录不足以给出可信日期估计。

## 证据

实时 API 原文、查询、状态计数、Milestone API 原文和 SHA-256 保存在：

`experiments/apple-mobile-runtime/evidence/project-1-status-refresh-981874C4-33D3-4040-AB44-7B0B5D96C6DB/`

Milestone #3/#8 描述更新后的实时回读和哈希另存于：

`experiments/apple-mobile-runtime/evidence/github-project-milestone-refresh-D58E7128-F540-4108-AE42-8428BAA8560A/`

本报告只刷新项目状态，不改变模型权重、macOS 默认 Python/MLX 入口、最低系统版本或真机验收口径；`.venv` 和原始实验资产继续保留复用。
