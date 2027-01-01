# Paint：iPhone 冻结条件的 15 步去噪回放（2027-01-01）

**Verified**：同一 iPhone 16 Pro Max、同一份 [研究 #80](80-paint-precise-iphone-pair-20270101.md) 中的 App，复用已部署的 dense Inner UNet 和 scheduler，把 Aloe、Robot 的完整 Python Quality 条件分别回读确认后输入手机。每例 15 步均消费设备自己前一步的 latent，以同一份 Python Quality 参考及 Mac 精确库回放比较。Mac 对 Python 两例均 75/75，最大 NRMSE 为 0；iPhone 的两例仍超限。将原生条件生成移出回放路径后，设备端去噪偏差仍存在。

| 样本 | iPhone 对 Python 通过项 | 首个超限 | 最大 NRMSE | 最低 cosine | 末步 latent NRMSE | XNU 峰值 MiB | MLX 峰值 MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Aloe | 68/75 | `guided_11` | 0.0216302968 | 0.9997660736 | 0.0067974407 | 2298.425 | 2188.402 |
| Robot | 58/75 | `guided_4` | 0.0358103376 | 0.9993586880 | 0.0121460217 | 2298.472 | 2190.262 |

**Verified**：每例 45/45 CFG 分支，回执 `success/completed`；时间表和 sigma 与 Mac 逐位一致，45 个浮点轨迹张量均有位差。两例无内存告警，MLX cache 释放到 0。相对 #80 的原生完整回放，冻结条件后两例通过项增加（Aloe 66→68；Robot 38→58），仍未达到逐项 NRMSE ≤ 0.01、cosine ≥ 0.9999。Aloe 末步现在达标，Robot 的末步仍超限。本轮去噪探针不包含 VAE、烘焙或图集质量检查。

**Documented**：[双样本逐项 JSON](81-paint-iphone-frozen-trajectory-20270101.json) 含 150 项数值、输入与输出 SHA-256、峰值及完整证据索引。两个新 UUID 的原始回执、遥测、张量、命令和哈希均保留在本机。手机 App 中的精确编译库摘要已核对；设备运行时究竟选择哪一份库尚待直接验证。

## 固定前一步 latent 后的算子边界

**Verified**：新增诊断入口在 iOS 17 unsigned 构建通过，并在同一 iPhone 用已签名构建完成 Aloe `step_11`（t=266）及 Robot `step_4`（t=732）。Mac 同步重放该步，`noise` 和 `guided` 各自逐位匹配 Python。Mac 与手机的 `model_input`、timestep、`conv_in`、`norm1` 逐位匹配；图像支路的第一处可观察位差在 `conv1`。时间支路更早在 `linear_1` 出现位差，其 NRMSE 均低于 5e−7。

| 边界 | Aloe 不同元素 | Robot 不同元素 |
| --- | ---: | ---: |
| 时间支路 `linear_1` | 12 | 48 |
| 时间支路 `linear_2` | 120 | 84 |
| `conv_in` | 0 | 0 |
| `norm1` | 0 | 0 |
| `conv1` | 138,599 | 175,107 |
| `conv2` | 11,030,840 | 11,639,847 |

**Verified**：固定前一步 latent 时，手机对 Mac 的 guided NRMSE 分别为 `0.0089241413`、`0.0067404135`（cosine `0.9999601855`、`0.9999772833`），均通过该单步数值门槛。两份 trace 各含 12 个内部观测张量，三路 CFG 完成，无内存告警，释放后 cache 为 0。步号 15 在设备上被拒绝，未启动推理或发布输出。

**Hypothesis**：卷积实现和传播可能主导剩余偏差；目前 `conv1` 的捕获点在 SiLU 和卷积之后。不能排除激活或卷积布局等因素，也不能从两端 `norm1` 位级一致推断 GPU 实际选用了哪一份 Metal 库。

**Blocked**：#13 保持开放。下一步以相同 `norm1 → SiLU` 输入对照 iPhone 与 Mac 的激活、加偏置前卷积输出，并核实实际装载的 Metal 库。iOS 最低版本仍为 17.0，q8 保持 opt-in。
