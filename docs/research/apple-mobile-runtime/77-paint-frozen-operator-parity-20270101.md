# Paint 冻结算子逐项校验（2027-01-01）

**Verified**：在 `4d1e9424069ab84d146254bb2fbf959b94d606fd` 上构建 `BlockParity --paint-operators-frozen`，用相同的冻结输入和 dense FP16 权重在同一台 Mac 的 GPU 上执行两个 timestep 投影和第二个 down block 首个 ResNet 的 `conv2`。独立调用复现了原始 Python 参考；Python MLX 0.32.4、0.32.5 和当前 Swift 的全部 22 个输出逐位一致。

| 样本 | timestep：两个投影 × 两种行数 | conv2：batch / control / inject | Swift 与两个 Python 环境的差异位 |
| --- | ---: | ---: | ---: |
| Aloe | 4/4 | 7/7 | 0 |
| Robot | 4/4 | 7/7 | 0 |

**Documented**：timestep 重放使用 12 行和重建的 36 行输入；原始 batch 参考只保留前 12 行，运行时之间比较完整输出。每层使用它自己的冻结输入。`conv2` 使用 36 行 batch、各 3 个 12 行 control 和 inject 输入，直接比较完整输出。Swift 采用生产使用的 fused `addMM`、NHWC/OHWI `conv2d` 和 bias；Swift 内置 MLX 为 `cfc675e9e59cb6ee29a647cf8fe87ef844eff879`。证据只覆盖这些固定操作数和孤立算子，不排除完整计算图中的输入、布局、融合或其他算子差异。

**Verified**：用只读 mmap 检查已存在的 Swift step14 诊断。两样本的 `model_input`、`timestep`、`noise_14`、`guided_14` 各与 [研究 #75](75-paint-frozen-step-cli-20270101.md) 的 sequential 和 batched 输出逐位一致（16/16）。两个样本的 Python batch 与 sequential 在 `down_0_attn_0` 也逐位一致；与 Swift `branch_0.down_0_0_0.residual` 对照，差异已出现在无条件分支的第一个 spatial transformer 残差输出：

| 样本 | NRMSE | cosine | 不同的 FP16 元素 |
| --- | ---: | ---: | ---: |
| Aloe | 0.0012680895 | 0.9999991960 | 11,974,793 / 15,728,640 |
| Robot | 0.0013650664 | 0.9999990683 | 12,022,880 / 15,728,640 |

**Documented**：见[算子比较 JSON](77-paint-frozen-operator-parity-20270101.json)和[内部边界回读 JSON](77-paint-frozen-operator-parity-20270101-boundary.json)。完整算子输出、脚本、守卫日志、输入/输出哈希和 CLI 负例保存在 `experiments/apple-mobile-runtime/evidence/paint-frozen-operators-20270101-b3d60b2b-3192-4528-b5aa-8d81ea4c9f81/`；两个大张量文件保存在 `paint-frozen-internal-boundary-4f20c66f-b12b-4941-951d-1240c4fd427f/`，未覆盖。

**Hypothesis**：第一处偏移位于第一个 spatial transformer 内部或此前。当前 Swift 诊断缺少可比的更早边界，下一次只采样 `time_embedding`、`conv_in`、首个 ResNet 和首个 spatial transformer 的输入/输出，再用冻结操作数区分上游差异与算子差异。

**Blocked**：此次没有改生产路径或 q8 默认策略，也未重新跑真机。[#13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 仍开放，待候选通过两样本冻结门槛，再安排完整真机回放。
