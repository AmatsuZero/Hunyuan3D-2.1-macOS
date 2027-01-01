# Paint dense AddMM 调度边界（2027-01-02）

**Verified**：在同一个由 `6912e68` 和锁定 mlx-swift 0.33.1 构建的 Mac GPU 诊断程序中，三路孤立投影的原生 FP16 fused AddMM 均走 NAX。保留 FP16 并改走普通 Steel 后，三路均逐位复现已保存的 iPhone 16 Pro Max 输出。前一阶段的 FP32 + TF32 off 也得到相同输出，但对这三路投影，升精度并非必要。

| 投影 | NAX FP16 相对 iPhone 位差 | Steel FP16 相对 iPhone 位差 |
| --- | ---: | ---: |
| 首个 spatial `proj_in` | 22,565 | 0 |
| self-attention output / albedo | 16,678 | 0 |
| self-attention output / material | 11,028 | 0 |

**Verified**：对同一个 Robot frozen step 4，三组均关闭 Winograd、完成全部 CFG 分支，结束后 MLX 缓存为零。原生控制与保存的 Mac trace 全部十个张量逐位一致。切换后首个 `proj_in` 与 iPhone 逐位一致，但完整 `guided_4` 和 `noise_4` 的差异略升。两种 Steel 路径的十个张量逐位相同。

| Mac 变体 | 600 个 fused AddMM 的实际调度 | 对已存 iPhone `guided_4` NRMSE | `noise_4` NRMSE | MLX 峰值 MiB |
| --- | --- | ---: | ---: | ---: |
| 原生 FP16 | 528 NAX regular / 72 NAX thin | 0.002718510 | 0.000483991 | 1,805.22 |
| Steel FP16 | 531 Steel regular / 69 Steel split-K | 0.002742055 | 0.000490724 | 1,805.60 |
| Steel FP32 后转 FP16 | 531 Steel regular / 69 Steel split-K | 0.002742055 | 0.000490724 | 2,262.78 |

**Hypothesis**：NAX 与 Steel 的调度差异可以解释这三路投影的跨端位差。单独更换 fused AddMM 不足以解决冻结整步的残差。下一处应检查匹配输入下的无偏置投影及其他 Transformer 边界，区分独立算子误差和误差传播。

**Documented**：诊断补丁仅应用于临时源码副本，主干运行时和默认 Quality/q8 策略未调整。[复核脚本](../../../experiments/apple-mobile-runtime/paint-dense-dispatch/README.md) · [逐张量指标与 SHA-256](99-paint-dense-dispatch-20270102.json)。原始回放、调度日志、构建日志与补丁保存在本地证据目录 `paint-dense-dispatch-step-3AFD71CB-902A-4E2B-AC36-555E75E8D538`。

**Blocked**：没有在 iPhone 上运行该诊断版，也没有采集 iPhone 的 AddMM 调度。Issue #13 仍需同一签名候选的 Robot/Aloe 连续 15 步与 PBR 验收。
