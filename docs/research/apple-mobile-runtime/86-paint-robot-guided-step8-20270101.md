# Paint：Robot 第 8 步的前一步 latent 对照（2027-01-01）

**Verified**：在 [研究 #85](85-paint-winograd-frozen-trajectory-20270101.md) 中，关闭 Winograd 后，Robot 的第一处 Mac/iPhone 连续轨迹超限为 `guided_8`。本轮复用[研究 #83 的双端诊断构建](83-paint-conv1-isolated-replay-20270101.md)，沿用相同 Python Quality 条件、dense 权重和 scheduler，固定第 8 步（从 0 计数，t=466）。Mac 和 iPhone 均在进程启动时关闭 Winograd。分别把 Mac 连续轨迹的 `latent_7`、iPhone 连续轨迹的 `latent_7` 作为两台设备的共同输入。每次设备回放使用新 UUID，输入回读的 SHA-256 一致。

| 两端使用的前一步 latent | Mac 对 iPhone 的 guided NRMSE | cosine | 通过三路噪声 |
| --- | ---: | ---: | ---: |
| 各自连续轨迹 | 0.0183889 | 0.9998309244 | — |
| 同一 Mac `latent_7` | 0.0030895 | 0.9999952313 | 3/3 |
| 同一 iPhone `latent_7` | 0.0030902 | 0.9999952254 | 3/3 |

**Verified**：逐项门槛为 NRMSE ≤ 0.01 且 cosine ≥ 0.9999。当设备读取自己的 `latent_7`，它的冻结 `guided_8` 与自身连续轨迹逐位一致。两份连续 `latent_7` 本身仍通过门槛（NRMSE 0.0021240，cosine 0.9999977443），但将前一步输入对齐后，第 8 步 guided 从超限变为通过。换回另一台设备的前一步 latent 同样成立，说明前步差异对本步超限有直接影响；固定后仍有本步差异。

**Verified**：两种固定输入下，Mac/iPhone 的 `model_input`、timestep、图像支路 `conv_in`、SiLU、加偏置前后 `conv1`、`conv2`、两处归一化及首个 ResNet 输出均逐位一致。时间支路有小差异，但首个 ResNet 看到的时间投影逐位一致。首个 ResNet 之后的 `down_0_0_0.residual` 已有约 0.000632 NRMSE；这限定了后续排查范围，不能据此判定具体算子。两个真机回放均完成 3/3 分支，无内存告警，释放后 MLX cache 为 0。

**Documented**：[数值、真机 UUID 和证据索引](86-paint-robot-guided-step8-20270101.json) 包含两组各设备对自身连续轨迹的对照、原始输入来源和 SHA-256。原始遥测、回执、哈希和完整 trace 张量留在独立证据目录。

**Blocked**：这只覆盖 Robot 一个固定步，尚未修复自然连续轨迹或验证成品。下一步可用相同方法比较更早的噪声及 latent，并沿首个 ResNet 之后的边界定位剩余误差。#13 保持 In Progress；#15/#16 仍待对应设备。默认 Paint、q8 opt-in、iOS 17.0 下限均不变。
