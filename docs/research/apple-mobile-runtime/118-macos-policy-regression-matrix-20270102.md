# 研究 #118：macOS 五档执行策略全入口回归矩阵（2027-01-02）

- 关联：[Issue #24](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/24) · [Milestone #7](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/milestone/7) · [研究 #52](52-balanced-policy-closeout-20270101.md) · [研究 #109](109-macos-staged-loading-parity-20270102.md) · [研究 #114](114-macos-python-vs-swift-benchmark-20270102.md)
- 平台：Apple M5 Pro（48 GiB），独立无 Torch MLX 运行时，入口 `tools/quality_demo/run_mlx_end_to_end.py`
- 统一参数：`assets/demo.png`、`shape-steps=10`、`paint-steps=4`、`render-size=512`、`remesh-faces=10000`、`seed=42`（保留各策略默认 `octree_resolution` 与 `texture_size`）
- 证据目录（本地唯一归档，`SHA256SUMS` **6/6 OK**）：`experiments/apple-mobile-runtime/evidence/issue24-macos-policy-matrix-DDA128A2-A032-4C11-8285-BF59612EC810/`
- 机读摘要：[118-macos-policy-regression-matrix-20270102.json](118-macos-policy-regression-matrix-20270102.json)

## 1. 五档策略实测矩阵（`Verified`）

| 策略 (`--execution-policy`) | `octree` / `texture` | 总耗时 | Shape 耗时 / MLX 峰值 | Paint 耗时 / MLX 峰值 | 顶 / 面数 | `textured.glb` |
|---|---|---:|---:|---:|---:|---:|
| **`shape-only`** | `256` / — | **`28.40 s`** | `26.44 s` / `8,208.5 MiB` | — | `154,030 / 308,076` | — |
| **`default`** | `256` / `2048` | **`61.95 s`** | `25.14 s` / `8,208.5 MiB` | `28.07 s` / `17,435.1 MiB` | `154,030 / 308,076` | `727,240 B` |
| **`quality`** | `256` / `2048` | **`57.42 s`** | `25.78 s` / `8,208.5 MiB` | **`23.45 s` / `11,427.8 MiB`（`-34.5%`）** | `154,030 / 308,076` | `727,240 B` |
| **`low-memory`** | `256` / `2048` | **`53.21 s`** | **`23.01 s` / `7,026.1 MiB`（`-14.4%`）** | **`22.75 s` / `5,968.8 MiB`（`-65.8%`）** | `154,030 / 308,076` | `727,240 B` |
| **`ultra`** | **`384` / `4096`** | **`72.50 s`** | `27.45 s` / `8,208.5 MiB` | `23.73 s` / `11,427.8 MiB` | **`345,742 / 691,500`** | **`1,353,460 B`** |

## 2. 逐字节一致性与隔离审计（`Verified`）

- **`shape_mlx_torchfree.glb`**：`shape-only` / `default` / `quality` / `low-memory` **`4/4` 逐字节完全一致**（SHA-256 `6e41d9531a93e36a...`）。
- **`textured_mlx_torchfree.glb`**：`default` / `quality` / `low-memory` **`3/3` 逐字节完全一致**（SHA-256 `786e65afd8865f75...`）。
- **环境隔离**：全部 5 档均满足 `image_ops_backend=macos-native`、`cv2_loaded=false`、`forbidden_packages_installed=[]`、`forbidden_modules_loaded=[]`。
- **单测回归**：`tests/test_launchers.py` **27/27 OK**（`0.059 s`）。
- **策略边界**：默认 macOS Python/MLX 入口保持不变；`Balanced/q8` 继续保持显式 opt-in（见 [研究 #52](52-balanced-policy-closeout-20270101.md)）。
