# Paint baseline operator audit — 2027-01-01

状态：**Verified / Hypothesis / Blocked**

本阶段对 `origin/main=e3abf35e69260c8cd080e176b1c4b4e89eabd67c` 做只读 operator-level audit，目标是判断当前 dense 与历史精确 baseline 的首个严格差异能否继续归因到 `up_3_2_0` transformer 内部的单个 operator。没有修改 `./artifacts`、默认 macOS Python/MLX 入口、模型权重或既有回放证据。

## 已验证

- Current diagnostic seam 保存了 `step_11/branch_0/up_3_2_0` 的内部张量，并暴露 `norm1`、`norm2`、`norm3`、`proj_in`、self/reference/multiview/text/DINO attention、`feed_forward`、`proj_out` 和 `residual` 这些 operator 边界。
- Historical diagnostic seam 只保存了 `step_14/branch_0` 的 `up_3_2_0` 张量；它与 current `step_11` 不是同一 denoising step。
- Historical Swift replay 只保留 trajectory，未保留同输入的 `model_input`、`paint_dino`、`proj_in` 或 attention/feed-forward tensors。
- Current dense 与历史精确 trajectory 的首个严格失败仍是 `guided_11`；可比边界继续收窄到 `up_3_2_0` transformer interior。

## 不能宣称的结论

当前证据不能把 drift 归因到 self/reference/multiview/text/DINO attention、feed-forward、GELU 或任意单个 operator。直接比较 current `step_11` 与 historical `step_14` 会混入 step、fixture 和输入差异，不能作为根因证据。

## 阻塞与最小下一步

**Blocked**：缺少同一 historical source snapshot、同一 fixture、同一 step/branch 下的 operator tensors。最小下一步是恢复 historical source snapshot，用与 current 相同的 diagnostic seam 重新构建并回放 preserved historical input，再按 key、shape、dtype 和 SHA-256 比较每个 operator tensor。历史 source build 若继续在 nested `mlx` submodule checkout 阶段阻塞，应保留原始日志并保持结论为 **Hypothesis / Blocked**。

## 证据

UUID 目录：[`paint-baseline-operator-blocked-46C884D4-99E1-4D4C-A6E7-760067E56B10`](../../../experiments/apple-mobile-runtime/evidence/paint-baseline-operator-blocked-46C884D4-99E1-4D4C-A6E7-760067E56B10/)

- `blocked-receipt.json`：范围、可比性边界、输入路径和 SHA-256。
- `README.txt`：面向复核者的阻塞摘要。
- `evidence.sha256`：证据文件哈希。

