# iPhone 16 Pro Max · Increased 内存权限复测

**Verified**。2026 年 12 月 29 日，用户在 iPhone 上完成个人开发者信任。CoreDevice 随后成功启动已安装的 `org.hunyuan3d.experiments.MemoryProbe.personal`。设备运行 iOS 27.3.1（24C101）。普通 Baseline 与个人团队 Increased 在同一设备前台各完成一轮安全 CPU 分配，两轮采样热状态均为 `nominal`。

| Probe | 初始可用内存 MiB | 采样物理峰值 MiB | 峰值时可用内存 MiB | 峰值两项合计 MiB | 停止事件 |
|---|---:|---:|---:|---:|---|
| Baseline | 3,365.30 | 2,580.24 | 795.76 | 3,376 | 安全余量停止 |
| Increased | 6,133.01 | 5,014.22 | 1,129.78 | 6,144 | 系统内存警告后安全停止 |

两组在峰值时以 `phys_footprint` 加 `os_proc_available_memory()` 估算当时的进程预算。Increased 对应 **+2,768 MiB**。安全探测在预设保留内存或内存警告时退出，两组使用已安装的两个测试 bundle ID。系统实际终止的 Jetsam 阈值及全流程 Paint 仍待验证。

原始文件见 `baseline-cpu/cpu.jsonl`、`personal-cpu/cpu.jsonl`、`launch-cpu.json` 和 `device-details.json`。签名与首次启动失败回执保留在同级 `personal-increased-ipEH2U/`。
