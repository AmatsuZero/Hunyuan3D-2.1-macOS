# Paint historical/current matched baseline probe (2027-01-01)

> **Documented（2027-01-01 更正）**：[CFG 分支诊断修复](64-paint-cfg-diagnostic-routing-20270101.md)发现，下面记录的旧 current 外层投影混入了另一 CFG 分支。它们不能用于定位同分支的首个偏差；整步噪声和引导输出不受此标签问题影响。原始报告与 JSON 保留供复核。

## 结论

- **Verified**：历史源码和 current `main@63a71a65af79996254e1eef7a9db366628e5ab83` 均以本地锁定 MLX Swift 依赖编译出 macOS arm64 Release `BlockParity`；两份 build exit code 均为 `0`。
- **Verified**：历史/current 回放使用同一 Aloe dense `conditions.safetensors`、同一 FP16 Inner UNet、同一 scheduler 和同一冻结 `latent_10`。两份 conditions 容器 SHA 不同，但 27 个键的 shape、dtype 和原始字节全部一致。
- **Verified**：采集模式相对 control 模式在历史/current 两个二进制内均保持 `model_input`、`paint_dino`、`noise` 和 `guided` 逐位一致；历史 control 的 `noise_11`、`guided_11` 也逐位复现了既有历史 Swift trajectory。
- **Verified**：匹配输入的 `model_input` 与 `paint_dino` 逐位一致。step 11 / branch 0 的第一处空间 transformer `down_0_0_0.proj_in` 逐位一致；随后 `down_0_1_0.proj_in` 首次出现明显漂移（NRMSE `0.0996074637`，cosine `0.9951825087`）。`noise_11` NRMSE `0.0012961843`，`guided_11` NRMSE `0.0083241961`。
- **Verified**：在 step 0 / branch 0，`down_0_0_0.proj_in` 仅有 `3.689e-05` NRMSE，`down_0_1_0.proj_in` 为 `0.1889753313`，方向与 step 11 一致。
- **Hypothesis**：step 11 的早期差异可能来自第一处 transformer 的内部计算或其后的 residual block。需要对齐并采集第一处 transformer 的输出与第二处 residual block 的输入输出，才能区分两者。
- **Blocked**：尚未定位具体算子，未复跑 q8 或 iPhone 双样本门禁。

## 方法与边界

历史源码取自 `independent-paint-baseline.tar.gz`（SHA-256 `44ee7ed61b879ead4e55487fb3529947753a2505b8a59cb1d2dad95930a73b9f`）。该归档保留了 `c072def0` 之上的本地改动，不能仅凭该 commit 重建。当前源码从 `63a71a6` 导出；两版使用同一 `mlx-swift@4838dd6` / `swift-numerics@0c0290f`，并各自使用对应快照的 native 代码。观测补丁只在 scratch 应用。

两个版本均使用常驻 FP16 权重及 bounded sequential CFG。step 0 使用原始条件中的初始 latent；step 11 使用历史 Swift 的 `latent_10`，排除前 11 步的累积误差。每个版本分别运行 control 和 capture；选中的 branch 0 采集 16 个 transformer 的投影和 `up_3_2_0` 内部边界。NRMSE 为差值 L2 范数除以历史张量 L2 范数；[逐张量比较](63-paint-matched-baseline-20270101.json)保留 shape、dtype、SHA 和指标。

**Documented**：本次固定输入的 `guided_11` 不能替代 [完整轨迹验收](39-paint-gpu-replay-20261231.md)。之前 [#59](59-paint-baseline-operator-audit-20270101.md) 的 `up_3_2_0` 是另一组输入/采集条件下的观测位置；本次同输入同 step 的结果表明偏差在到达该 block 之前已存在。

## 证据与复跑

本地证据根为 `experiments/apple-mobile-runtime/evidence/paint-step11-matched-20270101-ef53c73b-f928-4e54-9764-0080f9f127b9/`。其中包含观测 patch、`prepare-probe.py`、两个构建日志、八次回放的原始张量及 JSONL、完整比较 JSON、环境说明和 SHA 清单。原始张量未纳入 Git。

应用两份观测 patch 并配置同一依赖后，在两个 Swift 包目录分别运行 `swift build -c release --product BlockParity --disable-sandbox`。复跑时使用新 UUID 证据目录，按版本和模式串行执行 `bash run-probe.sh historical control 11 0`（版本为 historical/current，模式为 control/capture，step 为 0/11），然后使用 `compare-probe.py --step 11 --branch 0` 生成比较；step 0 同理。
