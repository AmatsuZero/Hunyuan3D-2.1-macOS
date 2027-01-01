# Paint：iPhone 首个 ResNet 的卷积边界（2027-01-01）

**Verified**：在 [研究 #81](81-paint-iphone-frozen-trajectory-20270101.md) 的两个冻结单步（Aloe `step_11`、Robot `step_4`）上，Mac 与 iPhone 16 Pro Max 的 `model_input`、`conv_in`、`norm1` 和 `silu1` 均逐位一致。图像支路首个可观察位差已经出现在 `conv1_pre_bias`，也就是 `conv2d` 返回之后、加偏置之前。

| 样本 | 加偏置前位差 / 总元素 | 加偏置前 NRMSE | 加偏置后位差 | 单步 guided NRMSE |
| --- | ---: | ---: | ---: | ---: |
| Aloe (`t=266`) | 148,705 / 15,728,640 | 0.0001011849 | 138,599 | 0.0089241413 |
| Robot (`t=732`) | 188,763 / 15,728,640 | 0.0001624077 | 175,107 | 0.0067404135 |

**Verified**：两端用各自保存的卷积结果和模型 FP16 偏置，均能逐位重建 `conv1`。每个样本在各平台已有的 16 个张量（含 timestep）与 #81 的对应探针逐位一致；Mac `noise` 和 `guided` 与 Python 也逐位一致。时间投影支路仍有微小位差，未解释后续全部偏差。这只验证了两个冻结步的第零个 CFG 分支的 ResNet 内部边界；完整 15 步和 PBR 图集仍按 #80–81 的门槛验收。

**Verified**：本次 iOS 17 unsigned 构建成功；重新签名后安装到同一台 iPhone。两个真机 UUID 各完成三路 CFG，并各自记录 14 个内部张量；均无内存告警，释放后 cache 为 0。诊断态 XNU 峰值为 2513.74 / 2481.61 MiB（Aloe / Robot），不作为默认 Paint 的内存测量。

**Documented**：现有 `--trace-first-resnet` / `traceFirstResNet` 开关多记录两个中间数组，未增加推理中的 `eval` 边界。原始 safetensors、JSON、JSONL、两端构建和签名记录、上传回读校验和脚本保存在 [双样本 JSON](82-paint-iphone-conv1-boundary-20270101.json) 指定的本地证据目录。探针继续保持显式 opt-in，未改变 Quality 路由、q8 策略或最低系统版本。

**Hypothesis**：卷积计算本身或平台实际选择的实现路径可能导致初始位差；下一步需要用同一份激活和卷积权重做孤立重放，并核实 MLX 实际选用的 Metal 库及卷积路径。本轮核对了 App 内两份 metallib 的哈希，尚未观测实际加载路径。#13 保持开放。
