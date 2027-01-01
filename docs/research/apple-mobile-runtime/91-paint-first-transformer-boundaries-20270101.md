# Paint：固定首个 Transformer 输入后定位真机差异（2027-01-01）

**Verified**：Robot 冻结第 4 步使用同一 Mac FP16 投影后，Mac 与 iPhone 16 Pro Max 的首个 Transformer 在完整条件分支（CFG branch 2）上的输入、`norm1` 和外层残差的跳连输入逐位一致。第一个不同的已采样内部边界是 `self_attention_delta`，早于 `proj_out`。该增量有 10,138,946 / 15,728,640 个 FP16 元素位模式不同。

两端使用相同的 dense 权重、Python Quality 条件、Mac 的 `latent_3` 和 `MLX_CONV_WINOGRAD=0`。三路实际消费的投影各自与 donor 逐位一致。新增采集后，两端的原有 10 个输出张量各自在同一平台逐位复现 [上轮 donor 回放](90-paint-first-projection-substitution-20270101.md)，包括 `noise_4` 和 `guided_4`。

| 选取的跨端边界 | NRMSE（以 Mac 为参照） |
| --- | ---: |
| 消费的 `proj_in`、`norm1` | 0 |
| `self_attention_delta` | 0.0005459788 |
| `self_attention`（加回输入） | 0.0004015083 |
| `transformer_out` | 0.0009119388 |
| `proj_out` | 0.0008770600 |
| `residual` | 0.0005728383 |
| `guided_4` | 0.0027388575 |

**Documented**：[18 个边界、运行 UUID 与校验哈希](91-paint-first-transformer-boundaries-20270101.json)。iPhone 运行 `B5420240-CB12-43DD-9EF2-ED7626A2B2D4` 的输入回读和输出哈希通过，三路均完成，无内存告警，释放后 MLX 缓存为零。带完整张量采集的单轮峰值 footprint 约 2225 MiB，不能作为生产内存结果。

**Verified**：两端 BlockParity 与独立 Paint metallib 编译通过，签名 MemoryProbe 的部署目标仍为 iOS 17.0。Mac CLI 拒绝五种无效用法：缺失 donor、越界分支、缺失冻结步、非流式模式和冲突的 trace 参数。

探针只用于显式指定 donor 的冻结单步、逐路流式 CFG。Mac CLI 以 `--trace-first-spatial-transformer=2` 采集完整条件分支；iOS 夹具设置 `traceFirstSpatialTransformerBranch: 2`，同时启用 `traceSpatialProjInAll` 和 `substituteFirstSpatialProjIn`。投影的三路回读仍然保留，内部张量只采集指定分支。

**Hypothesis**：下一个可检验的边界在首次自注意力的 Q/K/V 投影、注意力计算和输出投影之间。这些算子内部尚未采样，无法将差异归因于其中任意一个。后续应从同一份 `norm1` 数据分离对照 albedo 和材质两路，再验证定位结果能否改善双样本连续轨迹。

**Blocked**：#13 的 Robot/Aloe 连续轨迹和 PBR 成品全流程尚未通过本阶段验证；#15/#16 仍待对应真机。默认 Quality 策略保持原样，q8 仍为 opt-in。
