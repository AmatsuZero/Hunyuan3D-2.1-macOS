# Paint Reference 与 Multiview 增量替换

日期：2027-01-02 · Milestone #8 · Issue #13

**Verified**：在 iPhone 16 Pro Max 上分别关闭、单独开启和同时开启两路注意力增量替换，四组回放均完成三个 CFG 分支，未收到内存告警，释放后 MLX 缓存为零。未开启替换的对照逐位复现了 PR #132 的全部 62 个 iPhone trace 张量。

**Verified**：每组只消费指定的 Mac 增量。回读同时确认两个原生计算的 delta、三个分支消费的空间 `proj_in` 以及选定分支消费的 Self Attention Q/K/V 都与对照逐位相同。替换会改变输出，但相对于 Mac，`guided_4` 的差异仍约为 0.00273。单独或联合替换这两个采样点，都没有消除这一残差。

| iPhone 回放 | Mac → `guided_4` NRMSE | Mac → `noise_4` NRMSE | iPhone 对照 → `guided_4` NRMSE |
| --- | ---: | ---: | ---: |
| 对照 | 0.002727710 | 0.000485039 | 0 |
| Reference | 0.002732287 | 0.000486590 | 0.002105227 |
| Multiview | 0.002727018 | 0.000484669 | 0.002093297 |
| 两者 | 0.002748225 | 0.000484663 | 0.002135661 |

**Documented**：四组共用 Robot 冻结第 4 步、默认 MLX 调度、`MLX_CONV_WINOGRAD=0` 和同一个从 `6a39c8218be2a18ca9c56c6e17bf743852d78862` 构建的候选。增量只注入 `down_0_0_0` 的 CFG 2 分支，使用 FP16 `[12, 4096, 320]`。复核方法见[回放脚本说明](../../../experiments/apple-mobile-runtime/paint-reference-multiview-substitution/README.md)。此诊断需要显式启用；Quality 默认入口与 q8 opt-in 策略不变。

**Verified**：macOS BlockParity、iPhoneOS BlockParity / MemoryProbe 和两端独立 Paint `metallib` 均构建成功；iOS 最低系统版本仍为 17.0。真机安装和四组 UUID 的 SHA-256 见[比较数据](97-paint-reference-multiview-delta-substitution-20270102.json)及本地 `experiments/apple-mobile-runtime/evidence/paint-reference-multiview-deltas-7D6D1C16-7C74-4DAA-A431-E8AAFBE0B966/`。真机回读、签名安装回执、候选补丁和构建日志均在该目录。

**Blocked**：上述证据仅覆盖一个样本、一个冻结步。Issue #13 仍需要同一候选的双样本 15 步与最终 PBR 输出验收。此处的替换结果不能作为放宽数值差异门槛的依据。
