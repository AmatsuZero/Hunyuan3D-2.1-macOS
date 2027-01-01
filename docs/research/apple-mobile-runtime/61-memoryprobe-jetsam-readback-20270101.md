# MemoryProbe Jetsam readback · 2027-01-01

返回 [MemoryProbe 预算与系统事件](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/MemoryProbe-Budget-System-Events-2026-12-31) · [Issue #19](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/19) · [Project #1 closeout matrix](48-project-1-closeout-matrix-20261231.md)

## 结论

**Verified / Blocked**。本阶段读取了本地真实 iOS 设备的两份新 Jetsam 报告，并把系统事件边界从“只有文件存在”推进到“报告内容可读、测试应用出现在进程表中”。报告没有把 `MemoryProbe` 或 Paint 标记为带终止原因的进程，因此没有声称获得 Paint 特定的 Jetsam 阈值。

## 设备与报告

- device id：`00008140-0008703436D3001C`
- 工具返回的确切 model identifier：`iPhone17,2`
- 系统：iOS `27.3.1`
- `JetsamEvent-2027-01-01-003256.ips`，incident `D344BFBD-8F05-4C7D-AC9D-15552F728D38`
- `JetsamEvent-2027-01-01-023144.ips`，incident `52AD31B0-B8ED-4C0F-9C64-4DFA790F1204`

两份报告都包含前台 `MemoryProbe`：

| 报告 | resident pages | lifetime maximum pages | 终止原因进程 |
|---|---:|---:|---|
| 00:32:56 | 1,849 | 170,864 | `momentsd: per-process-limit` |
| 02:31:44 | 1,888 | 170,164 | `misd: fc-thrashing`; `mediaanalysisd: highwater` |

iOS page size 为 16 KiB，因此 lifetime maximum 约为 2.6 GiB。这个值是 Jetsam 报告对该进程历史足迹的记录，不等价于系统阈值。

## 操作与边界

启动 `org.hunyuan3d.experiments.MemoryProbe.personal` 成功。随后 Mobile MCP 的 foreground/UI agent 连接超时，因此没有声称新的屏幕结果或 Paint 回放。没有清除应用数据，没有覆盖旧证据，也没有修改模型权重。

本阶段证据目录为本地 UUID 目录 `memoryprobe-jetsam-readback-20270101-6746E94F-A2B6-453F-804E-17702217B72B`，含回读摘要和 SHA-256。原始系统报告仍由设备 crash inventory 按上述文件名和 incident 保留；本报告不把“同一设备上存在 Jetsam 文件”扩大解释为“本次 Paint 被 Jetsam 终止”。

## Project / Milestone 状态

- #19：保持 `In Progress`。本阶段提升了系统事件读取证据，但没有完成 PID/时间归因和跨设备预算。
- Milestone #8：保持 open；#13、#15、#16 的 Paint 设备门槛仍未全部关闭。
- Project #1：保持 open；本阶段不改变 21/30 Done 的看板计数。

## 证据等级

- **Verified**：设备、系统版本、两份 Jetsam 报告、MemoryProbe 进程字段和显式 reason 进程均来自当前设备工具回读。
- **Documented**：Issue #19 与 Wiki 已同步该边界。
- **Blocked**：没有证据证明 MemoryProbe/Paint 是被终止进程，也没有 Paint 特定阈值。
