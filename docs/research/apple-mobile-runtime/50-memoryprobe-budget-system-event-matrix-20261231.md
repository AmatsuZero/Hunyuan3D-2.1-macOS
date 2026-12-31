# MemoryProbe budget and system-event matrix — 2026-12-31

状态：**Verified / Documented / Blocked**

本阶段把现有 iPhone 16 Pro Max MemoryProbe 回放整理成可复核的预算矩阵。它完成了 #19 的证据整理阶段，但没有把安全分配量误报成系统 Jetsam 阈值，也没有把未测试的 12 GiB iPhone 或 iPad 标成通过。

## 结论

- **Verified**：Baseline 安全 CPU 探针在同一设备上达到 `phys_footprint` **2,580.24 MiB**，对应 `cpuProbeAllocatedMiB=2,560`，峰值时 `os_proc_available_memory()` 为 **795.76 MiB**。
- **Verified**：个人签名 Increased 探针达到 `phys_footprint` **5,014.22 MiB**，对应 `cpuProbeAllocatedMiB=4,992`，峰值时剩余 **1,129.78 MiB**；该回放收到 Memory Warning 后按安全路径停止。
- **Estimated**：按峰值 `phys_footprint + os_proc_available_memory` 估算，Baseline / Increased 瞬时预算约 **3,376 / 6,144 MiB**，差值约 **2,768 MiB**。这只是当时运行状态的预算估计，不是系统终止阈值。
- **Verified**：MLX 微基准在释放数组并清空 cache 后，`mlxActiveBytes=0`、`mlxCacheBytes=0`，回收路径有效。
- **Verified**：Jetsam 探针最后观测到 `phys_footprint=3,349.43 MiB`、可用内存 `26.57 MiB`、`didReceiveMemoryWarning=true`，随后进程不再匹配。
- **Documented**：系统目录当日存在两个 `JetsamEvent-*.ips` 文件。
- **Blocked**：现有回执没有建立探针 PID、终止时间与某个 Jetsam 文件之间的严格对应关系，因此不能声称已测得精确 Jetsam 阈值。
- **Blocked**：本阶段没有 iPhone 17 Pro Max 或实体 iPad 数据，不能完成 #19 的多设备扩展。

## 证据边界

安全停止点、Memory Warning、释放后的 MLX 状态和系统日志文件存在性均有原始 JSON/JSONL 支持。`device-jetsam-01/jetsam.jsonl` 的最后样本是“最后观测到的安全边界附近状态”，不是“系统杀死阈值”。

原始文件没有被覆盖；本阶段将选定的 JSON/JSONL/报告复制进独立证据目录，机器可读清单和哈希见 [`manifest.json`](../../../experiments/apple-mobile-runtime/evidence/memoryprobe-budget-matrix-20261231-7F4B8B3A-1D9B-4E8D-A55A-7E17B1B4F7D2/manifest.json)。

## 对 Project / Milestone 的影响

- Project #1 条目 **#19** 从 `Backlog` 推进到 `In Progress`，因为已有可复核的单设备预算与系统事件边界证据。
- #19 仍保持 open；精确 Jetsam 归因和 12 GiB / iPad 扩展继续标为 **Blocked**。
- Milestone #3 的描述补充本矩阵链接和上述边界。

## 重建与清理

本阶段没有修改 `./artifacts`，没有删除原始 JSON、JSONL、日志或图片，也没有执行无范围 `git clean`。

## 2027-01-01 状态回读

- **Verified**：Project #1 当前 API 状态把 #19 标为 `Blocked`；Project 总体为 21 Done、3 In Progress、3 Blocked、3 Backlog。
- **Verified**：Milestone #3 仍为 open，#19 的单设备预算和释放证据仍可复核。
- **Blocked**：#19 的精确 Jetsam 终止归因、系统阈值和 iPhone 17 Pro Max / 实体 iPad 扩展仍没有新证据，因此没有把它改成 Done，也没有把现有安全分配量解释为系统阈值。
- **Documented**：最新 Project API 原文和哈希见 `experiments/apple-mobile-runtime/evidence/project-1-status-refresh-981874C4-33D3-4040-AB44-7B0B5D96C6DB/`；`.venv` 和原始实验资产继续保留复用。
- **Documented**：Milestone #3/#8 描述更新后的 API 回读和哈希见 `experiments/apple-mobile-runtime/evidence/github-project-milestone-refresh-D58E7128-F540-4108-AE42-8428BAA8560A/`。
