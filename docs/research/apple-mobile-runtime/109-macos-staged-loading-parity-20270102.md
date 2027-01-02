# macOS Paint：`low-memory` 分阶段加载与 `quality` 逐位一致及降峰实测（2027-01-02）

**Verified**：在 Apple M5 Pro（48 GiB，`MLX_ENABLE_TF32=0`）上验证 [PR #146](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/pull/146)（`1ccccb3def646e5963c74c69f899646680131078`）修复的 `MLXPaintPipeline(staged_loading=True, lean_reference_unet=True)`（`transformer_norm_eps=1e-6` 下沉至 `_load_reference()`）。

## 1. Aloe 15 步实测对照（`quality_eager` vs `low_memory_staged`）

| 指标 | `quality_eager` (`staged_loading=False`) | `low_memory_staged` (`staged_loading=True`) | 变化 |
| --- | --- | --- | --- |
| 初始化后 `dino` / `ref` / `inner` 为 `None` | `false / false / false` | **`true / true / true`** | 避免急加载 |
| 生成后 `dino` / `ref` / `inner` 为 `None` | `false / false / false` | **`true / true / true`** | 阶段释放 |
| `reference_cache_layers` | `16` | `16` | 一致 |
| 总耗时 | `64.73 s` | **`63.09 s`** | `-1.64 s` |
| **MLX 峰值内存** | `11,428.16 MiB` | **`5,971.46 MiB`** | **`-5,456.70 MiB (-47.7%)`** |
| `final_latents_nchw` | `de96f167...` | **`de96f167...`** | **逐位一致 (`true`)** |
| `albedo_images` | `5d356f49...` | **`5d356f49...`** | **逐位一致 (`true`)** |
| `mr_images` | `fd6452a0...` | **`fd6452a0...`** | **逐位一致 (`true`)** |

- **Verified**：与 PR #146 恢复前的回归行为不同（合并 `45b4e38` 曾绕过 `_load_reference()` 提前加载 Reference UNet），修复后的分阶段加载将 **Paint MLX 峰值直降 `5,456.70 MiB`（-47.7%）**，同时保证 `latents`、`albedo`、`metallic_roughness` 全部逐字节一致，且耗时略优。
- **Verified**：本轮同步复跑仓库单测合计 **243/245 通过**（`tests/test_mlx_*.py` 86/86、PR #146 相关 44/44、`Hunyuan3DKit/fixtures` 34/34、`model-bundle-v2` 11/11、`memory-probe` 18/18、其余单测 52/54；仅 `test_foreground_entries` 因环境未安装可选 `uvicorn` 导入 `gradio_app` 失败）。
- **Documented**：证据文件 `experiments/apple-mobile-runtime/evidence/issue24-pr146-e2e-079DE454-ADF6-4DE3-8138-FD69ADA909A8/staged-vs-quality/summary.json`。

## 2. 边界

- **Documented**：本结果验证了 Paint 阶段的 `staged_loading=True` 与 `quality`（均保留 batched CFG）完全无损等价；此前 [研究 #52](52-balanced-policy-closeout-20270101.md) 记录的 `full-03` 有损差异来自 sequential CFG，而非 `staged_loading`。
- **Blocked**：q8 组合量化严格门禁仍未通过，继续保持 opt-in；默认 macOS Python/MLX 入口和 iOS 17.0 下限不变。

[完整指标与哈希 JSON](109-macos-staged-loading-parity-20270102.json)
