# Paint 16×16 卷积补齐与历史基线（2027-01-01）

**Verified**：在 macOS arm64 Release 固定 Aloe step 11、CFG branch 0 的同输入对照中，首个不同的采样算子是 `down_block_2.resnets.0.conv1`。此前 `down_1_1_0.residual`、`down_block_1.downsample.conv`、resnet 输入与 `norm1` 均逐位一致。原生当前构建的 `conv1` NRMSE 为 0.0028424789，最大绝对差为 0.1875。

**Verified**：固定当前 timestep 行数为 12 时，仅关闭这一处卷积补齐，`conv1` 与历史逐位一致，首个差异移至同一 resnet 的 `conv2`（NRMSE 0.0031610202）。关闭全部 16×16 卷积补齐后，12 个检查点逐位一致，覆盖残差输出、`down_2_0_0.norm` 和 `proj_in`。这些开关只存在于隔离探针；发布源码保留现有策略。

| 当前探针配置 | 首个不同的边界 | 相对历史 `guided_11` NRMSE |
| --- | --- | ---: |
| 原生 36 行 timestep，补齐开启 | `down_block_2.resnets.0.conv1` | 0.0083241961 |
| 12 行 timestep，补齐开启 | 同上 | 0.0082533980 |
| 12 行 timestep，仅关闭首处 `conv1` 补齐 | `down_block_2.resnets.0.conv2` | 0.0082928232 |
| 12 行 timestep，关闭全部 16×16 补齐 | 12 个局部检查点均一致 | 0.0082517647 |

**Verified**：最后一组的整步差异仍在。第二次投影采集复现了相同的整步输出；三组下采样阶段的六个投影及 `mid_0_0.proj_in` 逐位一致，下一处不同的已采样投影为 `up_1_0_0.proj_in`，NRMSE 0.000319447、最大绝对差 0.03125。比较范围是固定一步的一条诊断分支；`guided_11` 仍由三个 CFG 分支计算。

**Verified**：历史与当前原生探针的 control/capture 各自逐位一致，并分别复现了 [#64](64-paint-cfg-diagnostic-routing-20270101.md) 的固定一步输入、整步输出和两个边界。两版本共享相同 Aloe conditions、FP16 权重、scheduler、冻结历史 `latent_10` 和固定的 MLX Swift 依赖。每次局部采集要求 12 个张量键各出现一次。

**Hypothesis**：下一阶段从 `mid_0_0` 的内部和输出开始核对，依次比较 `mid_resnet_1`、`up_block_0` 及其上采样、首个 `up_block_1` 残差块。第一个不同的投影只是区间终点，不能据此把剩余误差归因给 up path 某个算子。

**Blocked**：当前证据不支持变更 Quality 的补齐策略、放开 q8 默认、完成同版本 iPhone 16 Pro Max 的 Aloe + Robot 验收或关闭 Milestone #8。

[12 个边界与整步输出](65-paint-convolution-padding-20270101.json) · [16 个投影后续对照](65-paint-convolution-padding-20270101-projections.json)

**Documented**：原始张量、命令、源码、构建与 GPU 守卫日志、输入和输出哈希位于 `experiments/apple-mobile-runtime/evidence/paint-down2-boundary-20270101-10ef73c7-8a1b-4db0-94a5-6d79a0d06428/`。
