# Paint 冻结 step14 CLI 诊断（2027-01-01）

**Verified**：在 `03f7ebab2dca206f54f67004057a623144fa204d` 基线的隔离 worktree 中，为 `BlockParity --paint-denoise-frozen` 增加可选的 `--step=0...14`。step 14 读取冻结轨迹中的 `latent_13`，用 `[12,4,64,64]` FP16 latent 和原始几何通道重建三路 CFG 输入，只执行一次 Inner UNet、CFG 合并和输出写入；不执行 solver advance，也不改变既有完整轨迹路径。

**Verified**：Aloe、Robot 各执行 batched 与 sequential 两种模式；4 次受控 GPU 回放全部成功。每个输出均包含 `model_input`、`timestep`、`noise_14`、`guided_14`，与原始 isolated driver 的 16 个张量逐位一致。原始实验的 6 次回放也确认 batched（36 行）和两次 sequential（每路 12 行）逐位一致。单步 MLX 峰值分别为 3.19 GiB 和 2.16 GiB。Aloe 和 Robot 的 guided 对 Python 仍分别为 NRMSE `0.014619223997` / cosine `0.999893142770` 与 NRMSE `0.015918114182` / cosine `0.999873309434`，均未达到 `NRMSE ≤ 0.01` 且 `cosine ≥ 0.9999`。

**Verified**：4 个负例均按预期拒绝且没有覆盖已有输出：step 15、非 frozen 模式携带 step、已存在输出、缺少前一步 latent。CLI 的 Swift parse、`git diff --check`、macOS BlockParity 构建与证据 SHA-256 回读通过。

**Documented**：实现位于 `Hunyuan3DKit/Sources/BlockFixture/PaintDenoisingFixture.swift` 与 `Hunyuan3DKit/Sources/BlockParity/main.swift`，操作说明补充到 `Hunyuan3DKit/README.md`。原始运行、守卫回执、负例日志、构建日志和 SHA 清单保留在 `experiments/apple-mobile-runtime/evidence/paint-frozen-cfg-batch-20270101-ea980d03-41d1-4040-95a0-83eecc3676d4/`。

**Blocked**：这项诊断排除了 frozen CFG 的 batch shape / sequential dispatch 作为该单步漂移的解释，但没有定位底层算子算术差异，不能据此放宽 Quality 门槛、修改默认入口或安排新的完整真机回放。下一步应继续沿现有 Inner UNet 算子边界比较相同 operands。

[逐项 CLI 对照 JSON](75-paint-frozen-step-cli-20270101.json)
