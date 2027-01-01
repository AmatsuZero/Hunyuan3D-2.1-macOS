# Paint Inner UNet 批次形状对照（2027-01-01）

**Verified**：固定第 14 步的 Python Quality 条件、上一步的 latent 和权重，在同一台 Mac 上对照历史 Swift 与当前 Swift。对齐 timestep 行数、16×16 卷积补齐和瓶颈 transformer 行数后，16 次回放全部成功。Aloe 和 Robot 的每个 CFG 分支各采样 27 个边界，两套构建在全部 162 个边界、六路噪声和两项 guided 输出上均逐位一致。带观测与不带观测的输出也逐位一致。这个结论仅覆盖冻结的一步。

**Verified**：Python 的 36 行整批计算逐位复现两例已存 oracle。拆为三次 12 行调用时，两例 guided NRMSE 都超过 0.01。单独把 timestep embedding 恢复为 36 行，仍无法让两例过线。

| 第 14 步对照（guided NRMSE） | Aloe | Robot |
| --- | ---: | ---: |
| Python 整批对 Python oracle | 0 | 0 |
| Python 三次 12 行对 Python 整批 | 0.01383747 | 0.01499237 |
| 仅恢复 36 行 timestep 对 Python 整批 | 0.01390389 | 0.01497326 |
| 对齐后的 Swift 对 Python oracle | 0.01453505 | 0.01586627 |

**Verified**：Python 整批与顺序执行的第一处已采样差异出现在 timestep embedding 的第一层线性投影（NRMSE 9.83×10⁻⁸）。第一个 down block 输出仍逐位一致；在第二个 down block，首个 ResNet 的 conv1 输出一致，conv2 输入已出现差异（Aloe / Robot NRMSE 3.57×10⁻⁶ / 4.42×10⁻⁶），conv2 输出的误差放大至 2.29×10⁻⁴ / 2.63×10⁻⁴。这是 Python unconditional 分支的观测。

**Hypothesis**：下一项算子对照应冻结 conv2 输入，再分别比较 timestep 投影、归一化与卷积输出。现有数据没有证明哪个 Metal kernel 造成 Swift 对 Python 的残余误差；两种语言各自的顺序输出也仍有差异。

**Blocked**：[Issue #13 双样本真机画质](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 仍未通过。此次实验未调整生产 Quality、q8 策略或 macOS 默认入口。

**Documented**：命令、GPU 守卫、原始张量与哈希位于 experiments/apple-mobile-runtime/evidence/paint-inner-unet-noise-20270101-21d8ec78-bac0-4e0d-8fd0-b49c59f7c0f9/。见[逐项结果](69-paint-inner-unet-batch-order-20270101.json)及[上一阶段的调度器和条件对照](68-paint-scheduler-condition-isolation-20270101.md)。
