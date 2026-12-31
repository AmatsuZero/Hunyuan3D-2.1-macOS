# Paint `up_3_2_0` Stage Closeout — 2026-12-31

## 阶段结论

- **Verified**：PR #76 已合入主干，merge commit 为 `801a7b62de87baa33f3c918f9330a162bf08a19a`。`PaintUNet`、`PaintTransformerBlock`、`PaintInnerUNet` 和 `PaintDenoising` 的内部诊断 seam 默认关闭，不改变默认 Quality 路径。
- **Verified**：诊断回放与同输入 control 回放的 47 个 trajectory tensor 在 key、shape、dtype 和原始 bytes 上全部一致。诊断结果保存在新的 UUID 证据目录中，未覆盖历史回放。
- **Verified**：`up_3_2_0` step 14 / branch 0 的 `proj_in` NRMSE 为 `0.00571765797`，完整 transformer 观测点 NRMSE 为 `0.10458086477`，`proj_out + residual` NRMSE 为 `0.00603128347`。这组诊断把差异收窄到 transformer 内部，但尚未完成同输入旧 source snapshot 与 current source 的逐算子闭合。
- **Verified**：current-source iPhone 16 Pro Max 回放此前已完成，run `C9BA57BD-9D3B-48BA-9E02-AC0FC892D324` 返回 `status=success` / `reason=completed`；GLB 结构、几何、UV、嵌入 PBR 和 coverage IoU `0.9999990920411506` 通过。
- **Verified**：q8 bundle layout audit、macOS/iPhoneOS MetalLib 和 BlockParity 编译门禁均通过；q8 严格跨主机轨迹仍失败，因此 q8 继续保持 opt-in，不进入默认 Quality 策略。
- **Hypothesis**：历史 dense baseline 的 source/build/kernel 根因仍未定位到 self attention、reference attention、multiview attention、text attention、DINO attention 或 feed-forward 的具体算子。
- **Documented**：Project #1 的 #8 继续为 `Done`，#13 继续为 `Validation`，#15/#16 继续为 `Blocked`；Milestone #8 仍有 3 个 open issues，因此项目页面不会显示为整体完成。

## 证据

- `docs/research/apple-mobile-runtime/43-paint-up32-internal-diagnostic-20261231.md`
- `experiments/apple-mobile-runtime/evidence/paint-up32-historical-input-02A3C2FF-4572-4F73-9F98-62DBC4D519FD/`
- `experiments/apple-mobile-runtime/evidence/paint-up32-default-control-6E2044EC-B2E3-43CA-BEBB-0BB134E08DF2/`
- `experiments/apple-mobile-runtime/evidence/paint-engine-current-source-device-BAF55054-DF09-4CD0-A40B-45147369AB98/`

## 下一阶段门禁

1. 读取旧 source snapshot，使用相同历史输入生成同名内部观测点；先比较 `model_input`、`paint_dino`、`proj_in`，再逐步拆分 transformer 内部 attention/feed-forward。
2. 对每次真机回放建立新的 UUID 证据目录，保留 receipt、telemetry、output hash、GLB、纹理和 trajectory；当前已有成功回放，不因重复探测而清理旧证据。
3. 只有在证据可重建且已归档后，才删除临时目录或无用 worktree；不使用无范围 `git clean`，不修改 `./artifacts` 权重。
