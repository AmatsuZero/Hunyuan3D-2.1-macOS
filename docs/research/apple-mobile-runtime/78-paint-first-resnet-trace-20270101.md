# Paint 首个 ResNet 的冻结边界（2027-01-01）

**Verified**：在 Apple M5 Pro 上，用 Aloe 和 Robot 的相同 Python 条件及 `latent_13` 冻结第 14 步（从 0 编号）。Swift 顺序 CFG 的首个可比偏差从[研究 #77](77-paint-frozen-operator-parity-20270101.md)的首个 spatial transformer 进一步收窄至无条件分支首个 ResNet 的 `norm1`。`conv_in` 逐位一致；与匹配 timestep 投影行数的 Python batch 对照，前 12 行 timestep embedding、两次线性投影及中间 SiLU 逐位一致。首个 ResNet 的时间投影也逐位一致。

| 边界（Swift 对 Python batch） | Aloe NRMSE / 不同的 FP16 元素 | Robot NRMSE / 不同的 FP16 元素 |
| --- | ---: | ---: |
| `norm1` | 0.0000034858 / 527 | 0.0000040297 / 501 |
| `conv1` | 0.0001103210 / 409,848 | 0.0001614621 / 457,538 |
| `norm2` | 0.0001402525 / 297,381 | 0.0001740285 / 330,538 |
| `conv2` | 0.0010566696 / 9,885,580 | 0.0012098942 / 10,000,799 |
| ResNet 残差输出 | 0.0009699408 / 8,476,717 | 0.0010712995 / 8,620,692 |
| Spatial transformer 残差输出 | 0.0012680895 / 11,974,793 | 0.0013650664 / 12,022,880 |

**Verified**：在 Python MLX 0.32.4 上单独重放 `conv_in → norm1`，两例均逐位复现 Python 捕获。给两层 `SiLU → conv + bias` 各自的冻结 Python norm 输出，逐位复现 Python 捕获；换成对应 Swift norm 输出，逐位复现 Swift 捕获。12 行和把相同输入复制到 36 行的结果相同。这些受试卷积的输出差异可由各自输入差异复现。此对照尚未解释 Swift `norm1` 与 Python 的差异来自 MLX 实现、布局，还是执行时机；也未验证替换首个 norm 能让末步通过。

**Documented**：新增可选诊断，只对流式顺序 CFG 的冻结单步生效：

```sh
BlockParity --paint-denoise-frozen CONDITIONS WEIGHTS SCHEDULER OUTPUT PYTHON_TRAJECTORY \
  --stream-inner-weights --step=14 --trace-first-resnet
```

输出仍是一次原子写入的 safetensors，包含原有 4 个张量及 `first_resnet.` 前缀的 12 个采样张量，只保留无条件分支。没有插入额外的执行边界。两例各约 215 MiB；交付版 32/32 张量与先行探针逐位一致。先行探针的四项基础张量与[研究 #75](75-paint-frozen-step-cli-20270101.md)两种 Swift 模式逐位一致（16/16），首个 spatial transformer 的残差与 #77 的完整捕获也逐位一致。缺少 `--step`、批量模式、非冻结轨迹和已有输出这四类调用均被拒绝。

**Documented**：[逐项数据](78-paint-first-resnet-trace-20270101.json)。原始张量、代码差异、日志、GPU 守卫记录及哈希保存在本机 `experiments/apple-mobile-runtime/evidence/paint-early-resnet-20270101-3e815995-206d-4d67-99df-cbdcffd9d3a7/`。此阶段未修改生产计算、iOS 17 下限或 q8 opt-in 策略。

**Blocked**：本轮没有形成通过冻结双样本 guided 门槛（NRMSE ≤ 0.01、cosine ≥ 0.9999）的候选，不安排完整真机回放，#13 保持开放。下一步将同一份 `conv_in` 与 norm 仿射权重送入 Swift 隔离 GroupNorm，区分内核实现与整图执行差异，并在两例上测量最小替换对最终 guided 的影响。第 14 步的结果不能直接推定历史第 11 步漂移起点。
