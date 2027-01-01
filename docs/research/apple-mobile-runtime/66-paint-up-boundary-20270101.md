+# Paint 中间块漂移边界（2027-01-01）

**Verified**：在 macOS arm64 Release、固定 Aloe 输入、step 11、CFG branch 0 的同输入对照中，生产源码和历史源码均使用 pinned MLX Swift 依赖；本阶段只修改隔离探针开关，未修改默认 Quality 策略、q8 opt-in 策略或生产源码。

**Verified**：历史/current 的 `model_input`、`paint_dino` 和 `timestep` 输入逐位一致。按 [#65](65-paint-convolution-padding-20270101.md) 将当前 timestep 对齐为 12 行并关闭 16×16 卷积补齐后，`mid_0_0.proj_in` 逐位一致，首个不同的采样点为 `mid_0_0.transform_output`（NRMSE `0.00000862426745`，最大绝对差 `0.001953125`）；整步 `guided_11` NRMSE 仍为 `0.00825176465`。

**Verified**：在上述已对齐配置上，只将 current 探针的瓶颈 transformer 行数从 36 改回历史的 12 行，32 个观测键就全部逐位一致，包括 27 个 branch 0 局部边界、三路 CFG 的 `noise_11` 和整步 `guided_11`。历史原生与 current 已对齐配置的 control/capture 各自逐位一致。结论限于冻结历史 `latent_10` 的这一步。

**Verified**：独立读取原始 safetensors，逐键复核 dtype、shape、逐位比较、NRMSE 和最大绝对差；四份源码及构建归档通过 SHA-256 校验。

| 探针 | 观测键 | 逐位一致 | 整步 guided_11 NRMSE |
| --- | ---: | ---: | ---: |
| current-native | 32 | 4 | 0.00832419614 |
| current-aligned-input | 32 | 7 | 0.00825176465 |
| current-mid12 | 32 | 32 | 0 |

**Hypothesis**：相同的行数对齐可能降低完整轨迹的漂移。需要保留相同输入与 Python Quality 门槛，在其他样本和真机上验证。

**Blocked**：生产代码仍保留现有策略；尚未完成 current-source iPhone 16 Pro Max 的 Aloe + Robot 完整验收，也不能据此关闭 Milestone #8。真机回放将使用独立 UUID 证据目录继续执行。

**Documented**：受测 current 源码为 `0d60ae1da85e59af0ea1bcd210fe0d0ccddba96f`。原始探针源码、命令、GPU 守卫、输入/输出张量和归档位于 `experiments/apple-mobile-runtime/evidence/paint-up-boundary-20270101-a006803d-0681-4fa5-86e0-019676af7a88/`。见 [逐键比较 JSON](66-paint-up-boundary-20270101.json)。
