# Paint Historical Swift vs Dense Baseline Comparison — 2026-12-31

## 结论

- **Verified**：历史 Swift dirty checkout replay 已与历史 dense baseline 完成正式 75-tensor trajectory comparison；两份输入文件均保留并记录 SHA-256。
- **Verified**：`timestep` 与 `sigma` 完全一致，`sigma_max_abs_difference = 0.0`。
- **Verified**：首个失败仍为 `guided_11`；共有 7/75 个张量超过 `NRMSE <= 0.01` 或 `cosine >= 0.9999` 门槛。最大 NRMSE 为 `0.020741765659219903`，最低 cosine 为 `0.9997849021500209`。
- **Verified**：历史 Swift replay 没有逐位重现历史 dense baseline，因此不能用这次结果证明 current source 是唯一差异来源。
- **Hypothesis**：source revision、Swift/MLX dependency、Metal build 或运行时 provenance 差异仍可能解释 drift；当前证据没有把根因归因到某一个 attention、FFN、GELU 或其他单一算子。

## 输入与证据

- 历史 dense baseline：`experiments/apple-mobile-runtime/evidence/paint-engine-matched-q8-20261231.cTSBc9/mac-aloe-dense/trajectory.safetensors`
  - SHA-256：`045482094ee50a5ff6ece6b31d487a9de967732255d1b6a18549a326224e040d`
- 历史 Swift replay：`experiments/apple-mobile-runtime/evidence/historical-swift-replay-ECF0A3FF-F853-4794-BF2F-1E8D4F6377CD/trajectory.safetensors`
  - SHA-256：`e076a41bc03558e3d111742b86a15f964d8eacc4a0f1f4be9734c536c7b21bd7`
- 本次比较证据目录：`experiments/apple-mobile-runtime/evidence/historical-swift-baseline-compare-D67FFEDC-1D7A-4AAF-8F6A-063015408E91/`
  - `compare.json`：原始比较输出
  - `summary.json`：机器可读摘要
  - `command.txt`：可重放命令
  - `input-sha256.txt`：输入哈希
  - `manifest.sha256`：证据目录文件哈希

## 比较口径

比较器为 `Hunyuan3DKit/fixtures/paint_denoise.py`，使用同一 15-step trajectory schema，逐项检查三路 noise、guided prediction 和 latent。该比较只证明历史 Swift 与历史 dense baseline 的关系；它不替代 `model_input`、`paint_dino`、第一处 Inner UNet branch 和 current Swift 的 checkpoint 级比较。

## 后续边界

1. 继续保留 `model_input → paint_dino → first Inner UNet guided branch → Python dense → historical Swift dense → current Swift dense → current q8` 的比较顺序。
2. 在取得同输入的 historical Swift `model_input` / `paint_dino` checkpoint 前，历史 drift 根因保持 **Hypothesis**。
3. q8 仍为 **Documented / opt-in** 诊断策略，不改变默认 Quality 入口。
4. #13 仍保持 **In Progress**；该比较没有达到 iPhone 16 Pro Max 双样本 strict dense acceptance。
