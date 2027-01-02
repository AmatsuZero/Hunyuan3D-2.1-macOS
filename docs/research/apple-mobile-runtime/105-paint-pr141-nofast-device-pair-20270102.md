# Paint：PR #141（`-fno-fast-math`）双样本真机复验（2027-01-02）

**Verified**：使用 [PR #141](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/pull/141)（merge SHA `f8927a1861662e2c6a99fc2a83cd741cc784df8c`）编译的 iPhoneOS Paint `default.metallib`（SHA-256 `7b9d4e591ff87b766397acf3d8e3807ab2d3168760330d78bef15ab8cb7d2801`，MLX 库保持 `34acf28976468aab11688f672c22001e94331645a5b84060ee68e1ff1ce497ba` 不变，iOS `minos 17.0`）重新签名安装后，在 iPhone 16 Pro Max 上完成了 Aloe 与 Robot 双样本完整 Paint 回放。

两例均返回 `success/completed`、`verify.exit=0`，完成 45/45 顺序 CFG 分支与 12 张视图，无内存告警，释放后 MLX cache 为 `0`；两套 `result.sha256` 与 `validation/SHA256SUMS` 均回读通过。

## 1. 条件张量逐位对齐（对比 `applegpu_g16p` Python）

| 条件张量 | Aloe：PR #137 → **PR #141** | Robot：PR #137 → **PR #141** |
| --- | ---: | ---: |
| `cos_384` / `sin_384` | `8.6e-8` / `2.7e-7` → **`0.0` (exact)** | `1.0e-7` / `2.6e-7` → **`0.0` (exact)** |
| `cos_24576` / `sin_24576` | `8.9e-7` / `2.9e-6` → **`0.0` (exact)** | `9.6e-7` / `2.7e-6` → **`0.0` (exact)** |
| **`model_input`（整个 `PaintVAEEncoder`）** | `0.0014136` → **`0.0` (exact)** | `0.0014717` → **`0.0` (exact)** |
| **`paint_dino`（1.1B DINOv2-Giant）** | **`0.0` (exact)** | **`0.0` (exact)** |
| `paint_text` | **`0.0` (exact)** | **`0.0` (exact)** |
| `PaintReferenceUNet` `down_0_0_0` | `0.0040048` → **`0.0001334`（30×↓）** | `0.0037987` → **`0.0001250`（30×↓）** |
| `PaintReferenceUNet` `up_2_0_0` | `0.0050334` → **`0.0001229`（41×↓）** | `0.0294759` → **`0.0001326`（222×↓）** |
| `PaintReferenceUNet` `up_3_2_0` | `0.0103833` → **`0.0001237`（84×↓）** | `0.0085891` → **`0.0001282`（67×↓）** |
| **精确一致总数** | **`11/27` exact** | **`11/27` exact** |

## 2. 端到端指标与资源（对比 `applegpu_g17s` Python Quality）

| 样本 | 运行 UUID | 耗时 s | XNU / MLX 峰值 MiB | 轨迹通过 | 最大 NRMSE | 最低 cosine | `latent_14` NRMSE / `max_abs` | `quality-v2.json` | 图集 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Aloe | `5C7B14AA-92A5-4C06-B887-2ACF4B8919C3` | 1057.54 | 2619.61 / 2341.55 | 67/75 | 0.0228893 | 0.9997381 | **0.0084673** / **0.3855**（`true`） | **`passed: true`** | **通过** |
| Robot | `8DB767D1-D704-4E3B-BC81-35CCAB7B7478` | 1059.70 | 2658.21 / 2341.55 | 33/75 | 0.0540335 | 0.9985398 | 0.0238261 / 1.7998（`false`） | `passed: false` | 失败 |

- **Verified**：Aloe 即使相对 `g17s` Python Quality，`quality-v2.json` 也已从 `false` 变为 **`passed: true`**（`latent_14` NRMSE `0.0104992 → 0.0084673`、`max_abs` `1.6370 → 0.3855`、`worst_view_ssim` `0.998268 → 0.998612`、`max_view_mae` `0.1916 → 0.1811`）。
- **Verified**：Robot 的最大 NRMSE 从 `0.0646693` 降至 `0.0540335`（-16.4%），`worst_view_ssim` 从 `0.995142` 升至 `0.995931`，`max_view_mae` 从 `0.6470` 降至 `0.5813`，`coverage IoU 0.9999995460`，但图集 `albedo` / `material` MAE 为 `1.2274` / `1.4923`。
- **Verified**：中断轮次予以保留（未覆盖、未复用 UUID）：Aloe `D705278F-4C4A-4911-ADF8-A490FA389909` 在 `encode_start` 3.75 s 处停写已终止并保存现场；Aloe `BFCB92FA-AC59-4950-88DB-E721AD57AD82` 在 `848.96 s`（`step_12_branch_1_up_3_2_0_end`）因 `leftForeground` 安全停止，MLX cache 归零。

**Documented**：相对 `g16p` Python 完整管线（`task-226`），即便 `PaintReferenceUNet` 已收敛至 `~0.00012`（82%–86.5% 位一致、`max_abs=0.001953`），经 15 步 FP16 CFG 放大后仍使 Aloe 在 `guided_12`（41/45，max `0.021614`）、Robot 在 `guided_10`（32/45，max `0.040241`）超限。这说明 15 步 FP16 CFG 对 `1e-4` 量级的单层扰动本身即高度敏感。[完整指标与哈希 JSON](105-paint-pr141-nofast-device-pair-20270102.json) · 本地证据 `experiments/apple-mobile-runtime/evidence/paint-issue13-nofast-math-D5B9F18A-473A-447F-AD99-096C3171F036/`。

**Blocked**：Aloe `quality-v2.json` 已通过，但双样本相对 `g17s` 的严格 75/75 轨迹与 Robot 图集仍未通过，因此 [Issue #13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 与 Milestone #8 保持打开。需要维护者显式决定验收口径（是否对 A18 Pro 等非 NAX 设备采用按 GPU 架构匹配的 `g16p` 参考 + 视觉/图集门槛，以及是否继续定位 `PaintReferenceUNet` 剩余的 `~0.00012` 差异）。q8 保持 opt-in，默认 macOS Python/MLX 入口和 iOS 17.0 最低版本不变。
