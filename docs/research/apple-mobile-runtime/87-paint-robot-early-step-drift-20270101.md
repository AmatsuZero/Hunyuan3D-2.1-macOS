# Paint：Robot 早期去噪偏差（2027-01-01）

**Verified**：在 [研究 #86](86-paint-robot-guided-step8-20270101.md) 固定前一步 latent 后，第 8 步可以通过。本轮固定 Robot 的第 0 步与第 4 步（从 0 计数）。Mac 与 iPhone 使用相同的 Python Quality 条件、dense Inner UNet 和 scheduler，进程均设 `MLX_CONV_WINOGRAD=0`；第 0 步采用初始输入，第 4 步共同采用 Mac 连续轨迹的 `latent_3`。

| 步号 | Mac 对 iPhone guided NRMSE（固定） | Mac 对 iPhone guided NRMSE（连续） | iPhone 自身固定对连续 NRMSE | 三路噪声（固定） |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0016802 | 0.0016802 | 0 | 3/3 |
| 4 | 0.0027188 | 0.0084126 | 0.0083624 | 3/3 |
| 8（研究 #86） | 0.0030895 | 0.0183889 | 0.0182898 | 3/3 |

**Verified**：第 0 步两端的固定噪声和 guided 输出各自逐位复现连续轨迹；第 4 步 Mac 同样逐位复现。跨设备的首次小差异从初始输入就已观察到，到第 4 步已受到前步 latent 的明显影响；第 8 步仍有本步差异，连续运行将其放大到超限。

**Verified**：第 0 步的首个 ResNet `conv1` 逐位一致，但 `conv2` 有 `0.00002295` NRMSE；第 4 步固定运行中，首个 ResNet 的两处卷积、归一化和输出均逐位一致，随后 `down_0_0_0.residual` 的 NRMSE 为 `0.0005871`。第 0、4 步的两次真机回放均使用新 UUID，输入回读及 SHA-256 校验通过，完成 3/3 分支，无内存告警，释放后 MLX cache 为 0。

**Verified**：新增首个 spatial transformer 探针，将第 4 步 branch 0 的首处可见差异定位到 `down_0_0_0.proj_in`。首个 ResNet 输出与 spatial `norm` 逐位一致。在相同输入下，`proj_in` 有 22,565 / 15,728,640 个元素的位模式不同，NRMSE 为 `0.00001252`；后续 `transformer_out` 为 `0.00091169`，`proj_out` 为 `0.00088550`，residual 为 `0.00058713`。这定位到一个观测边界。尚未独立固定投影权重和算子输入来归因或验证修复。

**Verified**：macOS BlockParity 和 iPhoneOS MemoryProbe 均完成本地编译。用同一候选代码的签名包在 iPhone 16 Pro Max 回放（UUID `5854568C-D19A-419F-AAA7-B1BA4AF654B9`），验证了输入回读、输出哈希、顺序 3/3 分支及释放后缓存归零。两端各自与旧探针比较，`model_input`、`timestep`、`noise_4`、`guided_4` 及共享的两个中间点逐位一致。macOS 上也验证了非流式配置会拒绝该探针。

**Documented**：探针命令为 `--trace-first-spatial`（iOS fixture 对应 `traceFirstSpatial: true`），仅用于单步冻结、顺序分支、流式加载且无权重驻留的模式；与 `--trace-first-resnet` 互斥。它只记录 branch 0，不参与默认推理。

**Documented**：[数据和证据索引](87-paint-robot-early-step-drift-20270101.json) 记录输入、逐项指标、回执和张量的 SHA-256。原始张量、遥测和日志保留在本机独立 UUID 目录。

**Blocked**：冻结单步未修复连续轨迹，也不包含成品验收。#13 保持 In Progress；#15/#16 仍待对应设备。默认 Paint、q8 opt-in、macOS 默认推理入口及 iOS 17.0 下限不变。
