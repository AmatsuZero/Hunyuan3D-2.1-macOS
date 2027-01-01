# Paint：Mac 关闭 TF32 后的 FP32 融合投影复现已存 iPhone 输出（2027-01-02）

**Verified**：复用 [#88](88-paint-spatial-proj-in-isolation-20270101.md) 和 [#95](95-paint-self-attention-output-projection-20270102.md) 的完整 FP16 操作数和 Swift 输出。Mac GPU 上的 MLX Python 0.32.5 在 `MLX_ENABLE_TF32=1` 时，FP32 `addmm` 一次转回 FP16 后逐位复现保存的 Mac 输出；在 `MLX_ENABLE_TF32=0` 时，同一配方逐位复现保存的 iPhone 16 Pro Max 输出。原生 FP16 `addmm` 在两种设置下都逐位复现保存的 Mac 输出。随后用主干 `8a2b4ff` 和锁定的 mlx-swift 0.33.1 构建 BlockParity；同一二进制在两个环境设置下重复验证了这一结果。四次 Swift 回放均无告警，结束后 MLX cache 回到 0。

| 投影 | 元素数 | 原 Mac / iPhone 位差 | Mac FP32（TF32 关闭）/ iPhone 位差 |
| --- | ---: | ---: | ---: |
| 首个 spatial `proj_in` | 15,728,640 | 22,565 | 0 |
| 首个 self-attention 输出，albedo | 7,864,320 | 16,678 | 0 |
| 首个 self-attention 输出，material | 7,864,320 | 11,028 | 0 |

**Verified**：对 K 维做 16、32、64、80、160 元素分块，按正序和逆序用 FP32 累加，最后加偏置并转 FP16。以 TF32 开启的 K32 正序为例，三路相对独立 FP64 参考（一次舍入到 FP16）的 NRMSE 分别为 `6.997e-6`、`6.969e-6`、`7.043e-6`，均低于原 Mac 的误差。该组仍比已存 iPhone 分别多出 21,133、15,709、10,338 个不同 FP16 元素。分块未进入 Paint 运行时。

**Hypothesis**：FP32 调度差异可以解释这三路孤立操作在原生路径上的位差。此处未记录 Swift Metal 内核 dispatch，也未在 iPhone 上重跑新配方；既不能用这些结果证明跨端一致的分块累加，也不能把该现象外推到完整去噪图。独立 FP64 投影参考与 #13 的 Python Quality 端到端验收基线是不同的检查。

**Documented**：[指标和证据哈希](98-paint-gemm-k-order-20270102.json) · [复核脚本](../../../experiments/apple-mobile-runtime/paint-gemm-k-order/README.md)。Python 筛选保存在 UUID 证据目录 `paint-gemm-k-order-49E44980-28BD-4FF3-9E98-E5A6EF211195`；Swift 复验、构建日志、固定位差和原始张量保存在 `paint-gemm-swift-dispatch-ECEB7C1F-DC15-480F-BD09-6120C9BD98F3`。

**Blocked**：#13 仍需同一签名候选完成 Robot/Aloe 连续轨迹和 PBR 验收。下一步用固定 Swift/MLX 构建确认实际投影 dispatch，再测该选择是否能改善完整冻结步；本轮未修改 Quality、q8 策略或最低系统版本。
