# Paint 无偏置 matmul 调度对照（2027-01-02）

**Verified**：在同一份由 `3be21b2` 和锁定 mlx-swift 0.33.1 构建的 Mac 诊断程序上，Robot 冻结第 4 步原生路径执行了 **912 次 FP16 matmul** 和 **600 次 FP16 AddMM**。分别切换调度时，日志确认对应算子退出 NAX，另一算子保持原调度。原生组逐位复现已存 Mac 的全部 10 个张量；四组的模型输入和 timestep 与已存 iPhone 一致，均完成 3/3 CFG 分支并释放 MLX 缓存。

| Mac 变体 | 对已存 iPhone 的 `guided_4` NRMSE | `noise_4` NRMSE | MLX 峰值 MiB |
| --- | ---: | ---: | ---: |
| 原生 | 0.002718510 | 0.000483991 | 1805.22 |
| 仅 AddMM 改走 Steel | 0.002742055 | 0.000490724 | 1805.58 |
| 仅 matmul 改走 Steel | 0.002747107 | 0.000494001 | 1762.72 |
| 两者均改走 Steel | 0.002719692 | 0.000486112 | 1763.08 |

**Verified**：另用研究 #92 相同的空间投影 donor 固定首个 self-attention 输入。原生控制逐位复现保存的 Mac 40 张量。两路输入在各组都与保存的 iPhone 逐位相同；切换 matmul 后，albedo/material 共六路 Q/K/V 的位差从 **65,457** 降至 **0**。SDPA 输出 NRMSE 仍约为 **0.000492 / 0.000490**，与原生组接近。开关作用于走该 Metal GEMM 入口的 FP16 matmul，包括其他层的矩阵乘；整步差异不能归因给单独六路 Q/K/V。

**Documented**：[逐张量指标、调度计数与输出哈希](100-paint-matmul-dispatch-20270102.json) · [重放与验证方法](../../../experiments/apple-mobile-runtime/paint-matmul-dispatch/README.md)。原始张量、守卫回执、构建日志与补丁在本地证据目录 `paint-matmul-dispatch-1F71F825-B73D-4EDF-BFBC-C37A2492AF5A`。

**Hypothesis**：矩阵乘调度能解释匹配输入下的六路 Q/K/V 位差；整步对照没有支持将这两个开关用于 Quality。下一步应验证更下游的跨端误差，或在双样本连续轨迹上验证能同时控制注意力和其他算子的候选。当前诊断没有进入生产运行时。

**Blocked**：本阶段使用已保存的 iPhone 张量，没有新真机回放。Issue #13 仍需同一签名候选完成 Robot/Aloe 原生条件、15 步连续轨迹与最终 PBR 验收。Quality 默认策略与 q8 opt-in 不变。
