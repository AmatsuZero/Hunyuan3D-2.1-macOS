# Paint checkpoint capture — geometry and DINO — 2026-12-31

## 阶段结论

- **Verified**：使用 current-source `BlockParity` macOS binary 和保留的 Aloe fixture，独立 `--paint-geometry` 回放成功（exit 0）。输出包含 `rgb`、六视角 normals、六视角 positions 以及四组 rotary tensors；输出文件 SHA-256 为 `geometry.safetensors` 的本地 manifest 所记录值。
- **Verified**：geometry 的 RGB view 与本次 DINO 回放使用的 `reference.rgb8` 逐字节一致（shape `512×512×3`，NRMSE `0`，cosine `1`）。
- **Verified**：独立 `--paint-dino` 回放成功（exit 0），输出包含 `hidden`（`1×257×1536`）和 `paint_dino`（`3×1028×1024`）。current Swift `paint_dino` 与已保留的 current dense `conditions.safetensors` 中的 `paint_dino` 逐字节一致（NRMSE `0`，cosine `1`）。
- **Hypothesis**：这些 current-source checkpoint 已排除“geometry RGB 输入或 DINO projector 在当前 source 中不稳定”作为首要解释，但不能单独证明历史 Swift baseline 的差异来源；历史 source 的独立 `model_input` / `paint_dino` tensors 仍缺失。
- **Documented**：本阶段不重复完整 Paint，也不改变默认 Quality 策略；q8 仍为 opt-in。真机 current-source 成功回放沿用既有 UUID 证据，不因本阶段的独立 checkpoint 采集重复安装。

## 可重建证据

证据目录：

`experiments/apple-mobile-runtime/evidence/paint-dino-current-checkpoint-3F75B8C2-8D18-4F47-A5A7-1C2E9D6B4F80/`

- `geometry.safetensors`：独立 geometry 输出（raw tensor，保留本地）
- `dino.safetensors`：独立 DINO hidden/projected 输出（raw tensor，保留本地）
- `geometry-rerun.jsonl`、`dino-run.jsonl`：原始 telemetry
- `geometry-rerun.exit`、`dino-run.exit`：进程结果，均为 `0`
- `checkpoint-compare.json`：shape、dtype、NRMSE、cosine 和 byte equality 对照
- `manifest.json`：运行输入、输出 SHA-256 和复现边界

首次 geometry 探测曾错误地把目录作为输出路径，原始失败证据仍保留在 `geometry-run.*`，不覆盖后续成功回放。

## 下一步

1. 继续使用已归档的 same-input checkpoint，向第一处 `Inner UNet guided branch` 推进。
2. 若需要拆分 `up_3_2_0` transformer 内部，增加默认关闭且范围受限的 attention/feed-forward seam，再按同一 UUID 证据规则回放。
3. 历史 baseline 的最终根因在取得历史 Swift `model_input` / `paint_dino` snapshot 前保持 **Hypothesis**；不得将 current-source equality 误写为历史 parity。
