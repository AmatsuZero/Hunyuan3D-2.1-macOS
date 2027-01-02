# Paint：修复 `PaintReferenceUNet` 的 `Transformer2D.norm` `eps=1e-6`（2027-01-02）

**Verified**：[研究 #106](106-paint-pr141-74of74-eps-audit-20270102.md) 已定位 Swift 与当前 Python Quality（`hy3dpaint/mlx_paint_pipeline.py:143`、`hy3dpaint/mlx_utils.py:919`、`26f72a0`、`6da1908`）之间的精确契约偏差：`PaintUNet.swift:255` 将 16 层空间 Transformer 的 `GroupNorm` 硬编码为 `eps: 1e-5`，而 Diffusers 与当前 Python Quality 对 `PaintReferenceUNet` 显式使用 `1e-6`（ResNet `norm1`/`norm2`、`conv_norm_out` 及生成 UNet `PaintInnerUNet` 保持 `1e-5`）。

## 1. 最小改动

- `Hunyuan3DKit/Sources/Hunyuan3DKit/PaintUNet.swift`：为 `PaintUNet` 增加默认 `transformerNormEps: Float = 1e-5` 参数，仅在 `spatialTransformer` 调用 `groupNorm(..., eps: transformerNormEps)`；`groupNorm` 默认仍为 `1e-5`。
- `Hunyuan3DKit/Sources/Hunyuan3DKit/PaintReferenceUNet.swift`：初始化 `PaintUNet` 时显式传入 `transformerNormEps: 1e-6`。
- `Hunyuan3DKit/fixtures/test_paint_contracts.py`：新增源码契约回归测试，锁定 `PaintReferenceUNet` 为 `1e-6` 且 `PaintUNet` 默认保持 `1e-5`。

## 2. 本机验证（macOS `BlockParity-res`，`MLX_SWIFT_METAL_MODE=resource`）

构建产物：`mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib` SHA-256 `c7d244bd9a429408b7743e1ea768cfa9083ed3c31e784a4ed4442e1361985993`（含研究 #79 `layer_norm.metal` `-fno-fast-math`），`Hunyuan3DKit_Hunyuan3DKit.bundle/Contents/Resources/default.metallib` SHA-256 `b1024e6804f49409bfeac60f4b590b727a993f3edf236ca4617c23a01e2c14a6`（PR #141 macOS 库）。

| 核验项 | 目标架构 / 口径 | 精确一致 | `max_nrmse` | `max_abs` |
| --- | --- | --- | ---: | ---: |
| Aloe `PaintReferenceUNet`（对照 Python `eps=1e-6`） | `applegpu_g16p` | **`16/16`** | **`0.00000000`** | **`0.00000000`** |
| Robot `PaintReferenceUNet`（对照 Python `eps=1e-6`） | `applegpu_g16p` | **`16/16`** | **`0.00000000`** | **`0.00000000`** |
| Aloe `PaintReferenceUNet`（对照 Python `eps=1e-6`） | `applegpu_g17s` | **`16/16`** | **`0.00000000`** | **`0.00000000`** |
| Robot `PaintReferenceUNet`（对照 Python `eps=1e-6`） | `applegpu_g17s` | **`16/16`** | **`0.00000000`** | **`0.00000000`** |
| Robot 冻结 `step_4`（`PaintInnerUNet` 默认 `eps=1e-5`） | `applegpu_g16p` | **`noise_4`, `guided_4` exact** | **`0.00000000`** | — |
| Aloe 冻结 `step_10`（`PaintInnerUNet` 默认 `eps=1e-5`） | `applegpu_g16p` | **`noise_10`, `guided_10` exact** | **`0.00000000`** | — |

- **Verified**：`PaintReferenceUNet` 在 `applegpu_g16p` 与 `applegpu_g17s` 上合计 **`64/64` 张量逐位一致（`0.0`）**；`PaintInnerUNet` 保持默认 `1e-5` 零回归。
- **Verified**：`Hunyuan3DKit/fixtures` 单测 **34/34 OK**、`swiftc -parse` 通过。
- **Documented**：证据目录 `experiments/apple-mobile-runtime/evidence/paint-ref-eps-fix-A116DCB4-AF5A-4D56-9107-D18F081E067F/`（`SHA256SUMS` 7/7 OK）。

## 3. 下一步与边界

- **Documented**：将本修复重新编译、打包并签名到 iPhone 16 Pro Max，用新 UUID 执行 Aloe 与 Robot 双样本完整 Paint 复验，检验相对当前 `hy3dpaint/mlx_paint_pipeline.py`（`applegpu_g16p` 与 `applegpu_g17s` 两份参考）的端到端对齐结果。
- **Blocked**：#13 与 Milestone #8 在新候选真机复验及非 NAX 验收口径决策前保持打开。q8 保持 opt-in，默认 macOS Python/MLX 入口和 iOS 17.0 下限不变。

[完整指标与哈希 JSON](107-paint-reference-norm-eps-fix-20270102.json)
