# Paint baseline checkpoint audit — 2027-01-01

状态：**Verified / Hypothesis / Blocked**

本阶段复用已有历史 Swift dense trajectory 和 current dense checkpoint，执行了一个只读、非完整 Paint 的最小对照。没有修改 `./artifacts`、默认 macOS Python/MLX 入口或模型文件。

## 证据

- UUID 证据目录：[`paint-baseline-checkpoint-audit-8D98BCE7-2427-4A76-8139-6374678FD2CA`](../../../experiments/apple-mobile-runtime/evidence/paint-baseline-checkpoint-audit-8D98BCE7-2427-4A76-8139-6374678FD2CA/)
- 复用的历史 Swift dense 条件：`paint-engine-matched-q8-20261231.cTSBc9/mac-aloe-dense`
- 复用的 current dense checkpoint：`paint-baseline-checkpoint-audit-A39F2C21-4525-4D92-B805-624F664A19EE/current-dense-output`
- 原始 `checkpoint-compare.json`、`trajectory-selected-checkpoints.json`、复现命令和 SHA-256 均保留。

## 结果

| 检查点 | NRMSE | Cosine | 判定 |
|---|---:|---:|---|
| `model_input` | 0.0012377298 | 0.9999992340 | **Verified / pass** |
| `paint_dino` | 0.0039901428 | 0.9999920394 | **Verified / pass** |
| `up_3_2_0` | 0.0108891388 | 0.9999407139 | **Verified / fail** |
| `guided_10` | 0.0094169866 | 0.9999556592 | **Verified / pass** |
| `guided_11` | 0.0106541551 | 0.9999432499 | **Verified / first strict fail** |
| `guided_14` | 0.0213060637 | 0.9997730097 | **Verified / max observed drift** |
| `latent_11` / `latent_14` | 0.0037374575 / 0.0069176562 | 0.9999930157 / 0.9999760742 | **Verified / pass** |

## 边界与下一步

- **Verified**：`model_input` 和 `paint_dino` 仍在合理误差范围内；漂移在 `up_3_2_0` 后被放大，并在 `guided_11` 首次越过严格门槛。
- **Hypothesis**：历史 baseline drift 位于 Inner UNet 的早期内部路径，当前证据不能归因到某一个 attention 或 feed-forward 算子。
- **Blocked**：历史 Swift 回放目录没有保存 `model_input`、`paint_dino` 或 first Inner UNet guided branch 的独立 tensor，因此不能与 current transformer seam 做逐点根因比较。
- **Next**：恢复 historical source snapshot/build 后，使用同一 diagnostic seam 重新生成历史内部 tensor；在此之前不重复完整 Paint，也不把 #13 标为 Quality 通过。
