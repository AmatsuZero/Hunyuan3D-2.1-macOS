# Paint GroupNorm 精度对照（2027-01-01）

**Verified**：在 `f648ee4333cb23bbfd1042294257892756643a52` 的隔离源码上，使用 Apple M5 Pro GPU 冻结 Aloe、Robot 的 Python Quality 条件和 `latent_13`，运行 Inner UNet 的第 14 步（从 0 编号）。6 次守卫回放全部成功；两例 control 的四个输出张量与研究 #72 的 fused 对照逐位一致。

只改变归一化和仿射计算的精度：在受试 GroupNorm 中用 FP32 完成两者，并在返回下游前恢复输入 dtype。局部模式只作用于第二个 down block（索引 1）首个 ResNet 的 norm1 与 norm2，每次共 6 个调用；全量模式覆盖三路 CFG 的 183 个调用。原始日志确认两种范围均命中。

| 模式 | Aloe NRMSE | Aloe cosine | Robot NRMSE | Robot cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| control | 0.014619224 | 0.9998931428 | 0.015918114 | 0.9998733094 |
| second-down-fp32 | 0.014600104 | 0.9998934252 | 0.015857336 | 0.9998742728 |
| all-fp32 | 0.014381279 | 0.9998965865 | 0.015897049 | 0.9998736454 |

**Verified**：两种干预都没有达到 NRMSE ≤ 0.01 且 cosine ≥ 0.9999。局部干预的变化很小；全量升精度对 Aloe 的收益更大，但 Robot 仍有约 0.0159 的误差。全量模式的单步 MLX 峰值为 2.175 GiB，对照两例最高为 2.164 GiB。结论限于这个单步实验，不能据此定位历史漂移的根因。

**Documented**：生产源码、默认 Quality 和 q8 opt-in 未修改。构建补丁、脚本、原始张量、日志和 SHA-256 清单保存在 [逐项数据](73-paint-groupnorm-precision-probe-20270101.json) 所列的本地 UUID 目录。

**Verified**：本次只读预检识别到 7 个有效签名身份，CoreDevice 枚举的 iPhone 16 Pro Max 隧道为 connected。

**Blocked**：签名身份和连接状态尚未证明可签、可装或通过 #13 的双样本验收。后续在有可比较的候选时继续完整轨迹和真机画质验证；#15/#16 的设备门槛不变。
