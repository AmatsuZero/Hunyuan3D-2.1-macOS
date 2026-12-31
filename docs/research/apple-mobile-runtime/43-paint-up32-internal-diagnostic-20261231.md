# Paint `up_3_2_0` Internal Diagnostic — 2026-12-31

## 结论

- **Verified**：在 `PaintUNet`、`PaintTransformerBlock`、`PaintInnerUNet` 和 `PaintDenoising` 增加了默认关闭的诊断 callback。观测点覆盖 `norm`、`proj_in`、self/reference/multiview/text/DINO attention、feed-forward、`proj_out` 和 residual；只在设置 `HY3D_PAINT_DIAGNOSTIC_DIR` 时落盘。
- **Verified**：iPhoneOS `MemoryProbeIncreased` 无签名编译通过，Xcode 27.3 / iOS 17 target 未改变。macOS `BlockParity` 编译通过。
- **Verified**：current-source macOS dense replay 成功，新的 UUID 证据目录为 `experiments/apple-mobile-runtime/evidence/paint-up32-historical-input-02A3C2FF-4572-4F73-9F98-62DBC4D519FD/`；`up-3-2-0.safetensors` 保存了 step 14、branch 0 的 11 个内部张量。
- **Verified**：诊断开关不改变默认推理结果。诊断回放与同输入、同模式的 control 回放的 47 个 trajectory tensor 在 key、shape、dtype 和原始 bytes 上全部一致；容器级 SHA-256 因 safetensors metadata 不同而不同。比较结果见该目录的 `control-compare.json`。
- **Verified**：对照保留的历史 Aloe Swift trace，step 14 / branch 0 的 `proj_in` NRMSE 为 `0.00571765797`、cosine `0.99998365447`；Transformer 完整输出（当前 `feed_forward` 观测点）NRMSE 为 `0.10458086477`、cosine `0.99453526062`；`proj_out + residual` 后 NRMSE 为 `0.00603128347`、cosine `0.99998181535`。
- **Hypothesis**：这组结果把历史 source/build 差异进一步收窄到 transformer 内部的 attention/feed-forward 数值轨迹；它没有证明某一个 attention 分支或 GELU 是唯一根因。历史 trace 的输入哈希与当前 replay 输入不同，不能把该比较当作严格同输入 parity。

## 实现边界

诊断接口只通过内部 package/private callback 传递，不改变默认 Quality 策略、q8 opt-in 策略、权重格式或 macOS 默认 MLX 推理入口。BlockParity 通过环境变量启用：

```sh
HY3D_PAINT_DIAGNOSTIC_DIR="$RUN/diagnostic" \
HY3D_PAINT_DIAGNOSTIC_STEP=14 \
HY3D_PAINT_DIAGNOSTIC_BRANCH=0 \
BlockParity --paint-denoise CONDITIONS WEIGHTS SCHEDULER OUTPUT --sequential-cfg-bounded
```

证据目录中的 `internal-compare.json`、`control-compare.json`、`replay.log`、`replay.exit`、输入哈希和 safetensors 原始文件均保留。未修改 `./artifacts` 下的模型权重。

## 下一步

1. 用同一份历史输入和旧 source snapshot 生成同名内部观测点，才能把 `proj_in` 到 transformer 内部逐算子比较闭合。
2. 真机 current-source 安装和回放继续使用新的 UUID 目录；本阶段的诊断 seam 已具备 iOS 侧复用条件，但尚未宣称完成新的真机 parity。
3. `up_3_2_0` 根因在完成同输入旧 source/current source 对照前保持 **Hypothesis**；Issue #13 和 Project #1 的 #13 继续保持 `Validation`。
