# Paint scheduler 与条件来源隔离（2027-01-01）

**Verified**：在 macOS 用同一 Swift 构建重放调度器。两例各将 Python 和 iPhone 的噪声原样作为输入，且使用各自相同的初始 latent、timestep 与 sigma。四组均精确复现各自的 15 步 guided 和 15 步 latent，连同 timestep 和 sigma 每组 32/32 个张量逐位一致，最大 NRMSE 为 0。已捕获差异不需要以 scheduler 漂移解释。

**Verified**：Mac dense 的 27 个条件键与对应 Python capture 逐位一致。iPhone snapshot 的 27 个键中，只有 paint_text 逐位一致；model_input 的初始 latent 部分也逐位一致，几何部分有数值差异。最大条件误差均出现在 Ref 的 up_2_0_0，Aloe / Robot NRMSE 分别为 0.03251464 / 0.01869189。两例的 paint_dino NRMSE 分别为 0.00937266 / 0.00105634。

**Verified**：使用相同 Python latent_13 固定 step 14，Mac Swift 探针使用研究 #66 的三项对齐配置比较两套条件。把 iPhone 条件全部换成 Python 条件可减少部分误差，但 guided 仍超限；逐组换 geometry、DINO、Ref 或 RoPE 也都不能通过这一门槛。

| 条件输入 | Aloe guided NRMSE | Robot guided NRMSE |
| --- | ---: | ---: |
| 全 Python | 0.01453505 | 0.01586627 |
| 全 iPhone | 0.01483130 | 0.01627854 |
| iPhone + Python geometry | 0.01452963 | 0.01604166 |
| iPhone + Python DINO | 0.01483177 | 0.01627720 |
| iPhone + Python Ref | 0.01471232 | 0.01606151 |
| iPhone + Python RoPE | 0.01474562 | 0.01621321 |

**Hypothesis**：以完全相同的 Python 条件和 latent_13 比较三路 noise_14，继续隔离当前 Inner UNet。此实验不能把剩余误差归因给某一个具体算子。

**Blocked**：未达到 [#13 双样本真机验收](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13)。生产默认 Quality、q8 opt-in、macOS 默认 Python/MLX 入口和最低系统版本保持原样。

**Documented**：原始张量、对照脚本、GPU 守卫、退出码与 SHA-256 位于 experiments/apple-mobile-runtime/evidence/paint-current-source-scheduler-20270101-9d527207-0907-4acf-88f3-2bfc6656934d/。见 [逐项结果](68-paint-scheduler-condition-isolation-20270101.json) 和 [双样本真机验收](67-paint-paired-device-acceptance-20270101.md)。
