# Paint 真机双样本验收与 Mac 对照（2027-01-01）

**Verified**：iPhone 16 Pro Max 使用同一个 Personal Team Increased 签包实测独立 Paint Engine。受测源码为 `0d60ae1da85e59af0ea1bcd210fe0d0ccddba96f`，二进制 SHA-256 为 `eaf68b0608b3eca22e24e4a8737077fafd09ba6163a26b30444a26102410247a`，部署目标保持 iOS 17。两例使用不同网格与 RGBA 输入，七项 fixture 输入各自与对应 Python 初始输入逐字节一致。

| 样本 | 回执 | 时间 (s) | XNU / MLX 峰值 (MiB) | 热状态 | 释放后 MLX cache |
| --- | --- | ---: | ---: | --- | ---: |
| Aloe | success/completed | 1057.92 | 2638.63 / 2341.55 | nominal → fair → serious | 0 |
| Robot | success/completed | 1137.53 | 2654.42 / 2341.55 | serious | 0 |

**Verified**：两例各有 15 步、45 个有序 CFG 分支，且保留七个输出、遥测和终态原始回执。数值对照分别使用各自的 Python Quality oracle。终点验收和完整轨迹是不同门槛。解码视图 SSIM 作为诊断。

| 样本 | 轨迹超限 | 最大 NRMSE / 最低 cosine | 最终 latent NRMSE / cosine | 图集 MAE（albedo / material） | seam p95 增幅 | 覆盖 IoU | 最低视图 SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aloe | 8/75 | 0.024846 / 0.99969135 | 0.009735 / 0.99995261 | 0.555 / 0.551 | +0.143 / -0.833 | 0.99999809 | 0.998019 |
| Robot | 27/75 | 0.046714 / 0.99890880 | 0.017640 / 0.99984446 | 1.080 / 1.335 | -2.246 / -0.529 | 0.99999955 | 0.997048 |

**Verified**：原门槛保持不变：75 个比较各自 NRMSE ≤ 0.01、cosine ≥ 0.9999；覆盖 IoU ≥ 0.995，两张图集 MAE 各 ≤ 1.0，两类接缝 p95 增幅各 ≤ 1.0，GLB 的几何、UV 顺序和内嵌贴图均要求精确匹配。

**Verified**：以两例历史 macOS dense 条件和冻结的前一步 latent，分别在 step 10、11、14 比较原生与 [#66](66-paint-up-boundary-20270101.md) 的三项对齐配置；对齐后 Aloe step 14、Robot step 11/14 的 guided 仍超限。受测历史 Mac 和 Python oracle 的 12 个 guided/noise 张量逐位一致。结果限定为冻结输入对照。

**Verified**：另用 Robot 历史条件做 macOS 完整 15 步回放，未冻结中间 latent。原生流式 sequential 与 bounded 整批 CFG 的 47 个张量（含 sigma/timestep）逐位相同。三项对齐只用于独立探针。

| Robot macOS 配置 | 轨迹超限 | 最大 NRMSE / 最低 cosine | 最终 latent NRMSE | 进程峰值 footprint (MiB) |
| --- | ---: | ---: | ---: | ---: |
| native | 16/75 | 0.049493 / 0.99877558 | 0.011784 | 2288.52 |
| aligned | 11/75 | 0.030716 / 0.99952819 | 0.009544 | 1702.61 |
| batched | 16/75 | 0.049493 / 0.99877558 | 0.011784 | 5145.89 |

**Blocked**：双样本真机质量验收仍未通过。保持 Issue #13 与 Milestone #8 开放。三项对齐改善了 Robot 完整轨迹，但不能达到 Python 门槛；整批 CFG 也未改善，且峰值更高。

**Hypothesis**：下一步在相同 Python 条件上重放 scheduler，分离首个超限 guided/latent 的误差来源，再隔离剩余算子。生产默认 Quality、q8 opt-in 和 macOS 默认 Python/MLX 入口未变。

**Documented**：真机 UUID 为 Aloe `C542731C-F59E-4765-B488-F23B48419329`、Robot `F2B58BC1-DDD0-4662-BA42-CA5B109B3E59`。原始张量、图集、GLB、遥测、构建身份、SHA-256、对照脚本和退出码保存在 `experiments/apple-mobile-runtime/evidence/paint-current-source-device-replay-6aebde0b-aaf4-431d-9d86-940843e1951b`；Mac 探针证据保存在 `experiments/apple-mobile-runtime/evidence/paint-frozen-two-sample-20270101-d5d98e45-19de-4835-8bea-a6dde598af4c`。见 [逐项结果 JSON](67-paint-paired-device-acceptance-20270101.json)。
