# Paint Inner UNet conv2 输入冻结对照（2027-01-01）

**Verified**：在同一 Python MLX 模型、同一第 14 步条件和上一步 latent 下，将顺序执行的三路 down_block_1.resnets.0.conv2 输入逐一替换为 36 行整批执行的对应切片。Aloe 和 Robot 的六路 conv2 输出均与整批参考逐位一致。无替换的顺序对照逐位复现了[研究 #69](69-paint-inner-unet-batch-order-20270101.md) 的结果。

| 样本 | 未替换 guided NRMSE | 冻结 conv2 输入后 guided NRMSE |
| --- | ---: | ---: |
| Aloe | 0.01383747 | 0.01371717 |
| Robot | 0.01499237 | 0.01507008 |

**Verified**：在相同输入下，本实验的 Python conv2 在 36 行和 12 行配置间逐位一致。只对齐该边界无法让两例通过 0.01 门槛。这个实验不覆盖 Swift 的 conv2。

**Hypothesis**：下一步冻结第二个 ResNet 与 attention 的输入，分别检查误差是从上游传入，还是算子在不同批次形状下产生。

**Blocked**：[#13 双样本真机画质](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 仍未通过。生产策略保持原样。

**Documented**：原始回放、替换脚本、守卫、输出和 SHA 保存在 experiments/apple-mobile-runtime/evidence/paint-conv2-frozen-input-20270101-d364e0b2-c85d-49ab-84b9-df824d61a6a6/。见[逐项 JSON](70-paint-inner-unet-conv2-freeze-20270101.json)。
