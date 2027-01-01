# Paint Engine Balanced 策略收口（2027-01-01）

## 结论

本阶段状态为 **Documented**：Quality 与 Low Memory 已有独立的 macOS 端证据；Balanced/q8 的组合策略仍不能作为默认质量路径。报告只收口策略边界，不修改默认 macOS Python/MLX 入口，也不修改 `artifacts/` 下的模型权重。

| 策略 | 当前结论 | 允许的产品语义 |
|---|---|---|
| Quality | **Verified** | 默认质量路径可以继续采用 lean FP32 Reference UNet、VAE chunk=1 和 batched CFG；三图成品与参考逐字节一致。 |
| Low Memory | **Verified / 有损** | 可作为显式低内存候选；顺序 CFG 能降低峰值，但会改变 latent 和最终资产，不能宣传为无损 Quality。 |
| Balanced / q8 | **Documented / Blocked** | q8 bundle 格式和单组件审计通过，但组合 q8 的跨主机轨迹和最终 latent 超出严格门限；继续 opt-in，不能进入默认 Quality。 |

## Quality：无损 macOS 策略

证据目录：

- `experiments/apple-mobile-runtime/round2-low-memory/results/full-03-quality/`
- `experiments/apple-mobile-runtime/round2-low-memory/results/quality-abba-01/`

`full-03-quality` 在 Robot、Coffee、Aloe 三例使用相同输入和生成参数完成完整 Shape + Paint + PBR。Quality 只启用 lean FP32 Reference UNet 与 VAE encode/decode chunk=1，保留 batched CFG。三例的 Shape、纹理 GLB、内嵌 albedo、metallic/roughness、四视角 PNG、watertightness、Euler characteristic、体积和 20k surface distance 均与对应 baseline 一致。

独立 ABBA 记录的平均峰值为：

- XNU `16.8030 GiB → 12.6043 GiB`，约下降 **24.99%**；
- Paint MLX `17435.1 MiB → 11427.8 MiB`，约下降 **34.45%**；
- 四件输出的 SHA-256 逐字节一致。

`full-03-quality/README.md` 的三例记录仍是本阶段的主证据；ABBA 用于说明在独立进程和交错顺序下结果稳定。

## Low Memory：明确有损的候选

证据目录：`experiments/apple-mobile-runtime/round2-low-memory/results/full-03/`。

Low Memory 通过分阶段加载和 sequential CFG 降低峰值，Robot 与 Aloe 的 XNU 峰值约从 `16.9 GiB` 降至 `12.3 GiB`。但 sequential CFG 改变了 latent 与最终导出资产，因此 `strict_identity=false`。它可以作为资源紧张设备的显式候选，不能替代 Quality，也不能让 #24 以“无损平衡策略”关闭。

## Balanced / q8：保持 opt-in

组合量化的汇总证据为 `experiments/apple-mobile-runtime/round2-quantization/results/paint-summary-01.json`，共 8 个样本、48 次 Paint 量化结果。q8 bundle layout、affine packing、DINO q8 和 Inner UNet q8 的单组件审计通过，说明失败不能归因于 malformed bundle。

### 当前组合回放的收益和质量边界

`experiments/apple-mobile-runtime/evidence/paint-engine-matched-q8-20261231.cTSBc9/mac-profile-matrix.json` 还保留了 Robot 与 Aloe 的同一 macOS Swift 构建对照。组合档为 `DINO q8 + Ref FP16 + Inner q8`，dense 档为同一输入的 dense 控制：

| 指标 | Dense 平均 | 组合 q8 平均 | 变化 |
|---|---:|---:|---:|
| 端到端秒 | 133.887 | 117.375 | -12.33% |
| XNU 峰值 MiB | 2634.94 | 2380.72 | -9.65% |
| MLX 峰值 MiB | 2526.71 | 2526.71 | 0% |
| 条件逐位通过 | 27/27 | 10/27 | — |
| 轨迹通过 | 75/75 | 21/75、49/75 | — |

这组数据完成了组合 q8 的独立收益记录，但两个样本仍不足以作为稳定负载时延的发布门禁；而且质量失败是实测结果。因此 #24 的正确状态仍是 **In Progress**：组合候选已被测量和拒绝默认放行，重复稳定负载回归仍是未完成的验收项。

当前 q8 设备输入和跨主机对照位于：

- `experiments/apple-mobile-runtime/evidence/paint-engine-current-source-device-BAF55054-DF09-4CD0-A40B-45147369AB98/device-input/`
- `experiments/apple-mobile-runtime/evidence/paint-engine-matched-q8-20261231.cTSBc9/`

严格门禁在 `up_2_0_0` 首次失败，trajectory 从早期 `guided_*` 开始超限；当前跨主机 q8 记录的最大 NRMSE 为 `0.0467465`，最低 cosine 为 `0.9989071`。因此 q8 的结论是 **Blocked**：可以继续作为实验开关和设备候选，但不能放开为默认 Quality 或宣称严格 parity。

## 对 Project #1 / Issue #24 的影响

- **Verified**：Quality 的无损 macOS 交付边界已经足够明确。
- **Verified**：Low Memory 的内存收益已经有证据，但它是有损策略。
- **Documented**：Balanced 的策略定义和 opt-in 边界已经固定。
- **Blocked**：#24 仍不能关闭；关闭前需要对默认入口兼容性、更多硬件或审阅后的 q8 质量门限作明确决策。

## Runtime contract（2027-01-01）

本阶段已在独立 `PaintEngine` 中固定执行策略契约：

- `Quality` 是默认策略，只接受 dense DINO、Quality Reference UNet 和 dense Inner UNet。
- `Balanced/q8` 只能通过 `BlockParity --paint-engine ... --balanced-q8` 显式选择，只接受 DINO q8、Reference FP16 bundle 和 Inner UNet q8。
- 混用模型或在默认策略下传入 q8 manifest 会在推理开始前拒绝，避免把实验性 q8 静默变成默认入口。

该契约的源码构建已由本机 `swift build --package-path Hunyuan3DKit --product BlockParity` 验证，结论为 **Verified**。真机安装与 current-source q8 回放仍不在本阶段范围内，结论为 **Blocked**。

本报告不改变 Project #1 的整体完成率，也不把 q8 或 Low Memory 的结果当作 iPhone 17 Pro Max / iPad 真机验收证据。
