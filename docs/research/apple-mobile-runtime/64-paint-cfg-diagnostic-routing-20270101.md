# Paint 顺序 CFG 诊断分支修复（2027-01-01）

**Verified**：顺序 CFG 每次调用外层 UNet 只传入一个分支，外层回调收到的组内编号因此总是 0；内层 transformer 回调已经使用全局分支编号。旧采集按 step、branch 和名称保存张量，分支 2 会覆盖标为分支 0 的外层边界。[旧报告](63-paint-matched-baseline-20270101.md)中的外层投影结论据此更正。实际去噪不依赖诊断键。

**Verified**：外层回调现在在交给采集器前加上该组的首个分支编号；分支合并执行时组起点是 0。BlockParity 的去噪诊断遇到重复键会报错，避免写出混合分支的诊断文件。

**Verified**：同一 Aloe dense 条件、FP16 权重、scheduler 和冻结历史 latent_10 下，macOS arm64 Release 固定 step 11 回放确认：修复前第一处外层 proj_out 的事件编号为 0、0、0；修复后三个分支的内层 feed_forward、实际投影输入和外层 proj_out 各只出现一次。修复前后及修复后的 control/capture，model_input、paint_dino、timestep、noise_11 和 guided_11 逐位一致。此验证针对诊断路由和固定一步的输出。

**Verified**：更正后，branch 0 第一处 feed_forward 与实际投影输入一致，直至 down_0_1_0.proj_in 的已采样边界均逐位对齐历史版本。此前 NRMSE 0.153214 的第一处 proj_out 差异是跨分支对照；旧文件中误标的 proj_out、residual 和第二处 proj_in 与修正后 current branch 2 的同名张量逐位一致。

**Verified**：重新按各自分支比较 16 个空间 transformer 的 proj_in、proj_out 和 residual。step 11 三个分支的首个非逐位一致投影均为 down_2_0_0.proj_in：

| CFG 分支 | NRMSE | 最大绝对差 |
| --- | ---: | ---: |
| 0 | 0.0016488366 | 0.0390625 |
| 1 | 0.0016610759 | 0.046875 |
| 2 | 0.0016109122 | 0.0546875 |

同一输入的整步 noise_11 NRMSE 为 0.0012961843，guided_11 为 0.0083241961。把 current timestep 行数从 36 改到 12，消除了已观测的 time.linear_2 差异（原 NRMSE 1.1012585e-08）；整步引导差异仍在（NRMSE 0.0082533980）。

**Hypothesis**：下一次在 down_1_1_0.residual 与 down_2_0_0.proj_in 之间拆查下采样、下一 residual block 和归一化。当前证据尚不能把真实漂移归因给具体算子。

**Blocked**：本次未执行 iPhone 16 Pro Max 同版双样本画质验收；Issue #13 继续进行中。q8 Quality 默认策略维持原状。

[路由及逐张量对照](64-paint-cfg-diagnostic-routing-20270101.json) · [三分支投影对照](64-paint-cfg-projection-sweep-20270101.json)

**Documented**：原始张量、日志、命令、观测补丁、构建回执与 SHA-256 位于 experiments/apple-mobile-runtime/evidence/ 下：

- paint-live-projout-20270101-fb03c8bc-3c46-44c7-b74c-f052ed7c40fb（修复前对照与构建补丁）
- paint-cfg-routing-20270101-5e1be604-5f20-4bee-8b0e-b17d7c5c6ed8（修复后 control/capture 和 timestep 对照）
- paint-cfg-projection-sweep-20270101-a4606615-478a-458b-afde-7aefca69cbc3（六次三分支回放）
