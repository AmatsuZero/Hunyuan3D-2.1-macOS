# Paint 真机严格 parity 诊断（2026-12-31）

状态：**Verified / Hypothesis**。本页把 2026-12-30 双样本输出与历史 Python Quality capture、历史 v22 签包证据做交叉核对，区分已经验证的差异和下一步待验证的构建原因。

## 已验证差异

对 Robot 和 Aloe 的新 UUID 输出执行：

```sh
python Hunyuan3DKit/fixtures/paint_engine.py compare \
  <python-quality-capture> <fixture> <iphone-output> --require-trajectory
```

| 样本 | 成品结构 | 条件逐位相同 | 首个轨迹失败 | 超限项 | 末步 latent NRMSE | 末步 cosine |
|---|---|---:|---|---:|---:|---:|
| Robot | 通过 | 9/27 | `guided_3` | 42/75 | 0.023826 | 0.999716 |
| Aloe | 通过 | 9/27 | `guided_10` | 8/75 | 0.008467 | 0.999964 |

共同精确的 9 个条件为四组 RoPE 正弦余弦和 `paint_text`。Robot/Aloe 的 `model_input`、`paint_dino` 以及多组几何条件发生变化。历史 Python capture 与历史 Swift 条件文件逐位一致，因此当前差异在进入 Inner UNet 之前已经存在。

原始比较文件：

- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-robot/python-quality-compare.json`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-aloe/python-quality-compare.json`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-robot/condition-diff.json`
- `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-aloe/condition-diff.json`

## 历史精确构建对照

历史 v22 真机签包的构建回执记录了：

- `build = 22`
- `minOS = 17.0`
- `sdk = iphoneos27.3`
- 构建命令显式传入 `MTL_FAST_MATH=NO`
- `binary SHA-256 = 1de340b383495ab5889aae4134ef6cbc24c5ae4205478fe2c595aba89e8fe9dbc`
- Robot/Aloe `phone-audit.json` 均为 `exact_tensors = 100`，`differing_tensors = []`

证据位于 `hy3d-upgrade-evidence/20261229/paint-adaptive.lRkWHzO1/down2-trace.TfHB5MGB/`，包括 `ios-build.log`、`verified.json` 和 `phone-audit.json`。

当前 `experiments/apple-mobile-runtime/memory-probe/MemoryProbe.xcodeproj/project.pbxproj` 的 Debug、Baseline、Increased 配置都声明 `MTL_FAST_MATH = YES`。这只是当前工程默认值的 **Verified** 事实。当前 2026-12-30 双样本没有保存对应的 App binary SHA、Xcode build command 或 metallib SHA，因此不能仅凭输出差异确认它们是否使用了相同的精确构建。

## 结论与下一步

- **Verified**：当前双样本的严格 Python parity 未通过，但成品结构、内存释放和 PBR 导出通过。
- **Verified**：历史 v22 的 `MTL_FAST_MATH=NO` 签包曾在同一 iPhone 16 Pro Max 上达到逐项精确 block parity。
- **Hypothesis**：当前双样本的首要风险是签包构建 provenance 漂移，优先检查 `MTL_FAST_MATH`、mlx-swift `default.metallib` 和 Hunyuan3DKit `default.metallib` 的 SHA-256，再与 v22 复现。
- **下一步**：用当前主干源码重新生成 Increased 签包，显式传入 `MTL_FAST_MATH=NO`，保存 binary/metallib/build-command receipt，再用同一 Robot/Aloe fixture 重跑。若 parity 恢复，收敛为构建门禁修复。若仍失败，再进入 `ConditionRaster`、DINO 和 `model_input` 的算子级定位。
