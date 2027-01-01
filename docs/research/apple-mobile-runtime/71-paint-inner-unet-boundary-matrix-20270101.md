# Paint Inner UNet 边界替换矩阵（2027-01-01）

**Verified**：在 macOS Python MLX 0.32.4 GPU 上，冻结 Aloe 和 Robot 各自的 Python 条件与 latent_13，只重放 step index 14。每例运行两个对照和八个干预：36 行整批对照逐位复现已存的 Python 噪声和 guided 结果；三次 12 行的无替换顺序对照逐位复现[研究 #70](70-paint-inner-unet-conv2-freeze-20270101.md)的顺序噪声。七次单独替换使用整批结果中对应分支的切片；联合替换同时替换两处 attention 输出和 downsample 输出。脚本断言每个指定替换在每路恰好触发一次。

| 实验 | Aloe guided NRMSE | Robot guided NRMSE |
| --- | ---: | ---: |
| 整批参考 | 0.00000000 | 0.00000000 |
| 无替换顺序对照 | 0.01383747 | 0.01499237 |
| resnet0.output | 0.01371717 | 0.01507008 |
| attention0.output | 0.01371717 | 0.01507008 |
| resnet1.conv1.input | 0.01406739 | 0.01498922 |
| resnet1.conv1.output | 0.01406739 | 0.01498922 |
| resnet1.output | 0.01383960 | 0.01485462 |
| attention1.output | 0.01383960 | 0.01485462 |
| downsample.output | 0.01386275 | 0.01492289 |
| 联合替换：两个 attention 输出 + downsample 输出 | 0.01371717 | 0.01507008 |

**Verified**：八种替换均未让任何一例达到 0.01 的 guided NRMSE 门槛。最优单点在 Aloe 是首个 ResNet 或首个 attention 输出，在 Robot 是第二个 ResNet 或第二个 attention 输出。Downsample 输出替换使 Aloe 略变差、Robot 略改善；联合替换使 Robot 变差。替换边界只能检验该切片是否足以恢复整步结果，不能据此判定相应算子产生了误差。

**Blocked**：本实验没有测试 Swift、完整轨迹或真机画质。两次 macOS 诊断的峰值 footprint 均约 21.8 GB，不能作为手机内存预算。[Issue #13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 的真机验收仍未通过。

**Hypothesis**：下一步在 Swift 实际顺序路径上，用冻结的 Python 输入对齐 timestep 投影、GroupNorm 与第二个 ResNet，再测试最小候选改动。先验证双样本单步、完整轨迹与内存，再安排签名真机回放。

**Documented**：原始张量、运行日志、守卫、脚本和 SHA 保存在 experiments/apple-mobile-runtime/evidence/paint-inner-unet-boundary-matrix-20270101-f92f1fde-734f-406f-8117-f09eb0413bb1/。见[逐项 JSON](71-paint-inner-unet-boundary-matrix-20270101.json)。
