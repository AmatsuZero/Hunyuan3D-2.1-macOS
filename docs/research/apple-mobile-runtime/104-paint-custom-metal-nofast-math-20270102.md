# Paint：为三个自定义数学 Metal 内核启用 `-fno-fast-math`（2027-01-02）

**Verified**：继[研究 #79](79-paint-layernorm-metal-precision-20270101.md) 为 MLX `layer_norm.metal` 启用 `-fno-fast-math` 及[研究 #103](103-paint-g16p-full-pipeline-audit-20270102.md) 定位剩余条件残差后，实测发现 `Hunyuan3DKit/fixtures/build_paint_metallib.sh` 此前对三个自定义精度敏感的 Paint Metal 内核仍使用默认 fast-math。仅对 `NormPow.metal`、`RoPE.metal`、`ReferenceGelu.metal` 补充 `-fno-fast-math` 后，实际生成的 `default.metallib` 三个内核相对 Python MLX 全部降至 **0 位差**：

| 内核（`default.metallib`） | 默认 fast-math 位差 | `-fno-fast-math` 位差 | 影响范围 |
| --- | ---: | ---: | --- |
| `RoPE.metal`（`rotaryFrequencies`） | `10 / 12`（`cos_24576`/`sin_24576` max_abs `1.53e-5`） | **`0 / 12`（逐位一致）** | 全部 8 个 RoPE 旋转位置张量 |
| `NormPow.metal`（`normPow`） | `47,846 / 65,536`（73.0%） | **`0 / 65,536`（逐位一致）** | `PaintVAEEncoder` 全部 GroupNorm |
| `ReferenceGelu.metal`（`referenceGelu`） | `2,562 / 65,536`（`max_abs 2.38e-7`） | **`0 / 65,536`（逐位一致）** | `PaintReferenceUNet` 全部 16 层门控 |

**Verified**：修改 `ReferenceGelu.metal` 的编译器 IR 对照显示，默认 fast-math 将 `value / sqrt(2)` 编译为近似 `fmul fast` 倒数乘，`-fno-fast-math` 恢复为精确 IEEE `fdiv`。`build_paint_metallib.sh macos` 与 `build_paint_metallib.sh iphoneos` 均编译通过并验证包含全部 9 个必需内核（6 个光栅化内核 + 3 个数学内核）：
- macOS SHA-256：`b1024e6804f49409bfeac60f4b590b727a993f3edf236ca4617c23a01e2c14a6`
- iPhoneOS SHA-256：`7b9d4e591ff87b766397acf3d8e3807ab2d3168760330d78bef15ab8cb7d2801`

**Documented**：本修复不修改 `rasterizer.metal` / `ConditionRaster.metal` 编译参数，不修改 Swift 运行时代码、q8 opt-in、默认 macOS Python/MLX 入口或 iOS 17.0 最低版本。[指标与哈希 JSON](104-paint-custom-metal-nofast-math-20270102.json) · 本地证据 `experiments/apple-mobile-runtime/evidence/paint-metal-nofast-4379070B-90D4-43A2-A264-B9C35B5BD31F/`。

**Blocked**：需使用新生成的 iPhoneOS `default.metallib` 重新打包、签名、安装并在 iPhone 16 Pro Max 上以新 UUID 复验 Aloe/Robot（验证 `cos_*`/`sin_*`、`model_input` 与 `PaintReferenceUNet` 改善幅度）。[Issue #13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 与 Milestone #8 保持打开。
