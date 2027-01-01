# Paint：Winograd 对双样本真机冻结去噪的影响（2027-01-01）

**Verified**：在同一 iPhone 16 Pro Max 上复用已安装的签名 MemoryProbe，分别用新 UUID 跑 Aloe 和 Robot 的 15 步冻结条件去噪。进程启动时设置 `MLX_CONV_WINOGRAD=0`；每一步使用本次运行的前一步 latent。与 [默认 iPhone 回放](81-paint-iphone-frozen-trajectory-20270101.md) 使用相同的 Python Quality 条件、dense Inner UNet 和 scheduler。两例新回放均从设备回读输入，核对 SHA-256，通过 45/45 个有序的 CFG 分支，收到成功回执，无内存告警，释放后 MLX cache 为 0。

| 参考 → 被测轨迹 | Aloe 通过项 / 最大 NRMSE | Robot 通过项 / 最大 NRMSE |
| --- | ---: | ---: |
| Python Quality → 默认 iPhone | 68/75 / 0.0216303 | 58/75 / 0.0358103 |
| Python Quality → 关闭 Winograd 的 iPhone | 73/75 / 0.0168103 | 62/75 / 0.0323014 |
| Python Quality → 关闭 Winograd 的 Mac | 73/75 / 0.0163397 | 64/75 / 0.0280059 |
| 关闭 Winograd 的 Mac → 同配置 iPhone | 75/75 / 0.0082364 | 71/75 / 0.0183889 |

**Verified**：逐项门槛为 NRMSE ≤ 0.01 且 cosine ≥ 0.9999；各对照的 timestep、sigma 逐位一致。关闭 Winograd 后，Robot 对同配置 Mac 最先超限于 `guided_8`，对 Python Quality 仍从 `guided_4` 起超限，末步 latent NRMSE 为 `0.0110454`。因此，[孤立 conv1 的逐位一致](84-paint-conv1-winograd-parity-20270101.md)没有延伸到双样本完整去噪，不能把关闭 Winograd 视为原 Quality 基准的修复。

| 样本 | iPhone XNU 峰值 MiB（默认 → 关闭） | 去噪耗时 s（默认 → 关闭） |
| --- | ---: | ---: |
| Aloe | 2298.425 → 1664.456 | 1007.846 → 1132.928 |
| Robot | 2298.472 → 1669.628 | 1097.245 → 1216.944 |

**Verified**：两例关闭 Winograd 的回放都少用了约 629–634 MiB 的 XNU 峰值内存，但耗时增加了约 120–125 秒。这是各配置各一次的遥测；Robot 全程为 `serious`，没有温控重复试验，不能据此给出普遍的速度结论。

**Verified**：用相同冻结 conv1 操作数在 Mac 扫 `MLX_CONV_WINOGRAD_TILE_BATCH=1,2,3,4,6,8,12`。逐张量比较表明，14 次输出的 `pre_bias` 和 `conv1` 都与各自 Mac 默认逐位一致；每档对保存的默认 iPhone 的 `pre_bias` 仍分别有 148,705 / 188,763 项位差。不同 safetensors 的文件散列不等于张量位差；该结果未覆盖 iPhone 的分块扫描。

**Documented**：[指标摘要、UUID、SHA-256 和原始证据索引](85-paint-winograd-frozen-trajectory-20270101.json) 记录超限项和分块对照。两例的原始目录保留逐项结果、回执、遥测和张量。[离线 verifier](../../../Hunyuan3DKit/fixtures/verify_paint_winograd_trajectory.py) 以参数接收 Python 捕获、Mac 回放、默认 iPhone 回放和关闭 Winograd 的 iPhone 回放目录，复核输入回读、终态回执、遥测、分支顺序及固定阈值；它不需要 MLX 或设备连接。历史默认设备回读张量的重复副本已清理，保留当时的校验日志、原始输入及哈希；新回放的回读张量均重新计算了哈希。

**Blocked**：#13 的成品验收还需要两例从原生条件到 PBR 和导出通过；本轮只有冻结条件去噪，无 VAE、烘焙或导出。下一项诊断以 Robot `guided_8` 的固定前一步 latent 对照单步三路噪声，先区分本步偏差与跨步传播，再决定是否需要定位新算子。默认 Paint、q8 opt-in、macOS 默认入口和 iOS 17.0 下限均未调整。#15/#16 仍待对应设备。
