# Paint：原生 PR #137 管线下 `applegpu_g16p` 逐模块核验（2027-01-02）

**Verified**：延续[研究 #102](102-paint-metal-arch-nax-parity-20270102.md)，在 PR #137 打包候选的 Aloe（`B72C08E3-FC82-45A3-AEBB-50E56F9F16FA`）与 Robot（`5660A592-EFE1-4D15-BC4C-8F36E1B38D24`）原生输出上，用 Mac Python MLX 设置 `MLX_METAL_GPU_ARCH=applegpu_g16p` 对条件生成、15 步去噪与 VAE 解码做逐模块核验：

| 模块 | Aloe（`g16p` Python vs iPhone `D5448834`） | Robot（`g16p` Python vs iPhone `D5448834`） | 结论 |
| --- | --- | --- | --- |
| `paint_text` | **exact（0.0）** | **exact（0.0）** | **Verified** |
| **DINOv2-Giant + Projector（`paint_dino`）** | **exact（0.0）**（相对 `g17s` 为 `0.01123419`） | **exact（0.0）**（相对 `g17s` 为 `0.00102398`） | **Verified** |
| **Inner UNet + UniPC 15 步（给定 iPhone `conditions`）** | **47/47 exact · `max_nrmse = 0.0`** | **47/47 exact · `max_nrmse = 0.0`** | **Verified** |
| `cos_24576` / `sin_24576` | `8.86e-7` / `2.89e-6` | `9.63e-7` / `2.68e-6` | **Documented**：`RoPE.metal` 的 `metal::pow` 舍入差 |
| `model_input` `latent(0:4)` | **exact（0.0）** | **exact（0.0）** | **Verified** |
| `model_input` `normal(4:8)` / `position(8:12)` | `0.00197` / `0.00119` | `0.00214` / `0.00113` | **Documented**：含 Swift 光栅化 `normal_0` 27 像素差（`max_abs=2`）与 `PaintVAEEncoder` 跨实现差 |
| `PaintReferenceUNet` `up_2_0_0`（FP32） | **`0.00503`**（相对 `g17s` 为 `0.03251`，缩小 6.5×） | `0.02946` | **Verified**（Aloe `TF32=1` vs `0` 仅差 `0.000025`） |
| `PaintVAEDecoder`（给定精确 iPhone `latent`） | **97.02% exact · MAE `0.0300` · max `6`** | **93.52% exact · MAE `0.0681` · max `14`** | **Verified**（较 `g17s` 略近） |

**Verified**：计入研究 #102 的四组冻结轨迹与本轮两组原生条件轨迹，在 Mac M5 Pro 上以 `MLX_METAL_GPU_ARCH=applegpu_g16p` 累计验证了 **6 条完整 15 步去噪轨迹、282/282 个张量与 iPhone 16 Pro Max 真机逐位一致（`max_nrmse = 0.0`）**，且两例 **1.1B 参数 DINOv2-Giant 条件输出均与真机逐位一致（`0.0`）**。

**Documented**：[完整指标与哈希 JSON](103-paint-g16p-full-pipeline-audit-20270102.json)。原始输出保存在本地：
- `experiments/apple-mobile-runtime/evidence/paint-metal-arch-full-C6694078-AAE8-4EB0-BD3F-309C76FC2439/`
- `experiments/apple-mobile-runtime/evidence/paint-metal-arch-pr137-cond-9F908AAC-4622-4BAD-BE75-7F8A2326E1D1/`

**Blocked**：当前剩余差异均集中在 `PaintVAEEncoder`、`PaintReferenceUNet` 与 `RoPE.metal`（而非 Inner UNet 或 DINOv2-Giant）。同时，在未获明确验收口径决策前，不擅自放宽 [Issue #13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 相对 `applegpu_g17s` Python Quality 的 `0.01 NRMSE` 门槛。建议下一步优先核验 `PaintVAEEncoder` 的 `groupNorm`/`normPower` 与 `RoPE.metal` `pow` 精度差异，并决定是否采用按 GPU 架构匹配的参考口径验收非 NAX 设备。q8 保持 opt-in，默认 macOS Python/MLX 入口和 iOS 17.0 最低版本不变。
