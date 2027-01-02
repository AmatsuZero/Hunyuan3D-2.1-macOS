# Paint：`MLX_METAL_GPU_ARCH=applegpu_g16p` 逐位复现 iPhone 16 Pro Max 双样本 15 步去噪轨迹（2027-01-02）

**Verified**：在 Apple M5 Pro（默认 `applegpu_g17s`，启用 NAX）上，仅设置环境变量 `MLX_METAL_GPU_ARCH=applegpu_g16p`（关闭 NAX，模拟 A18 Pro 调度）且不修改任何运行时或 MLX 源码，即在孤立算子、Robot 冻结第 4 步整步以及 Aloe/Robot 双样本 15 步闭环去噪（`Winograd=0` 与默认 `Winograd=1`）上**完全逐位复现**已保存的 iPhone 16 Pro Max 输出。

## 1. 孤立算子逐位对齐（`down_0_0_0` / branch 2）

| 算子 | 元素数 | `g17s`（M5 Pro）位差 | `g16p`（模拟 A18 Pro）位差 | `g16p` NRMSE |
| --- | ---: | ---: | ---: | ---: |
| 首个 spatial `proj_in`（AddMM） | 15,728,640 | 22,565 | **0** | **0** |
| `self_albedo` SDPA | 7,864,320 | 4,010,705 | **0** | **0** |
| `self_material` SDPA | 7,864,320 | 4,004,187 | **0** | **0** |
| `reference_albedo` SDPA | 7,864,320 | 4,096,541 | **0** | **0** |
| `reference_material` SDPA | 7,864,320 | 4,095,978 | **0** | **0** |
| `multiview` SDPA | 15,728,640 | 8,026,074 | **0** | **0** |

## 2. Robot 冻结第 4 步整步与 FP32 参考精度

**Verified**：在 batched-36（与 Swift `alignSequentialQuality` 等价）的 Robot 冻结第 4 步，`g17s` 逐位复现 Mac Swift 基线，`g16p` 逐位复现 iPhone 16 Pro Max 真机基线；以全 FP32（`MLX_ENABLE_TF32=0`、`MLX_CONV_WINOGRAD=0`）为参考，iPhone 的 `g16p` 路径精度**略高于** M5 Pro 的 `g17s` 路径。

| Mac Python 变体 | 对 Mac `w0` `guided_4` 位差 / NRMSE | 对 iPhone `w0` `guided_4` 位差 / NRMSE | 对 FP32 参考 `noise_4` / `guided_4` NRMSE |
| --- | ---: | ---: | ---: |
| `g17s_b36_w0` | **0 / 0** | 119,931 / 0.0027185098 | 0.0004547738 / 0.0022789715 |
| `g16p_b36_w0` | 119,931 / 0.0027187903 | **0 / 0** | **0.0004473030 / 0.0022469275** |
| `g17s_b36_w1` | 148,453 / 0.0056052510 | 148,853 / 0.0056048668 | 0.0010713247 / 0.0053340847 |
| `g16p_b36_w1` | 149,625 / 0.0054954343 | 148,665 / 0.0054828514 | **0.0010831697 / 0.0051870213** |

## 3. 双样本 15 步闭环去噪（188/188 张量逐位一致）

**Verified**：以研究 #81（`Winograd=1` 默认）和研究 #85（`Winograd=0`）相同的冻结 Python 条件为输入，在 Mac 上设置 `MLX_METAL_GPU_ARCH=applegpu_g16p`、`MLX_ENABLE_TF32=0` 运行全部 15 步：

| 样本与配置 | 对比 iPhone 16 Pro Max 真机 | 对比 Python Quality（`g17s`） |
| --- | --- | --- |
| Aloe `w0`（对照 `2DD0E74A`） | **47/47 exact · 75/75 · max NRMSE `0.0`** | 73/75（首个超限 `guided_13`，`0.0168102797`） |
| Robot `w0`（对照 `ED101F78`） | **47/47 exact · 75/75 · max NRMSE `0.0`** | 62/75（首个超限 `guided_4`，`0.0323013875`） |
| Aloe `w1`（对照 `7954FD4B`） | **47/47 exact · 75/75 · max NRMSE `0.0`** | 68/75（首个超限 `guided_11`，`0.0216302968`） |
| Robot `w1`（对照 `7B2CA0FE`） | **47/47 exact · 75/75 · max NRMSE `0.0`** | 58/75（首个超限 `guided_4`，`0.0358103376`） |

四组共 **188/188 张量逐位相同**、**300/300 指标 `max_nrmse = 0.0`**；同时对 `g17s` Python Quality 的每项误差均精确复现研究 #81 与 #85。这从实验上排除了 Inner UNet 移植错误、权重损坏、打包问题、SDPA 缺陷或 Winograd 实现错误——跨端差异 **100% 源于 Apple GPU 架构调度（`applegpu_g16p` Steel vs `applegpu_g17s` NAX）经 15 步 FP16 CFG 放大**。

**Documented**：[指标、输入引用与 SHA-256 JSON](102-paint-metal-arch-nax-parity-20270102.json)。原始证据保存在本地：
- `experiments/apple-mobile-runtime/evidence/paint-metal-arch-step4-F8128F3B-B72E-4746-A4F1-1F9D363A7989/`
- `experiments/apple-mobile-runtime/evidence/paint-metal-arch-15step-B59ADEFE-5FF9-4C54-9D5B-D75A96C2B3D4/`

**Blocked**：完整原生管线（`conditions.safetensors` + VAE 解码 + PBR 图集）的 `g16p` 对照正在独立验证中。由于未经用户明确决策不得放宽 [Issue #13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 相对 `g17s` Python Quality 的 `0.01 NRMSE` 门槛，#13 与 Milestone #8 暂时保持打开；建议在确认原生管线对照后，显式决定是否采用**按 GPU 架构匹配的 Python 参考（A18 Pro 使用 `applegpu_g16p`）**或 **FP32 精度基准**作为跨端验收口径。q8 保持 opt-in，默认 macOS Python/MLX 入口与 iOS 17.0 最低版本不变。
