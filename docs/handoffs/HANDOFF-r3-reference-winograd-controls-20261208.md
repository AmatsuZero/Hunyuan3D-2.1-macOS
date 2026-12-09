# R3 reference cache 与 generation Winograd 的交叉对照

2026-12-08，起点 `codex/torch-mps-upgrade@4e6bb4d`。reference384 的图 11 在两种 generation 策略下均对 reference cache 敏感。固定默认 generation，从 Torch cache 换到按行 MLX cache，图像峰值达 140/255。fixed512 在同一设置下为 28/255，通过 32/255 门槛。

## 同输入对照

复用上一阶段的新几何、相同噪声、六个视角和 15 步 UniPC。两侧均为 MLX fp16 generation。Torch cache 来自 Torch/MPS fp16 reference，按行 MLX cache 来自开启 `HUNYUAN_MLX_REFERENCE_ROWWISE_LINEAR2=1` 的 fp32 MLX reference，生产这份 cache 时关闭了 Winograd。下文的 Winograd 均指 **generation**。使用候选 venv、1 GiB MLX 空闲缓存限额和关闭 MPS 自动 fallback 的环境。预检、作业文件锁、每次运行的完整 argv、进程及队列状态见证据目录。

在 reference384 和 fixed512 上分别补跑 Torch reference 关闭 Winograd 的完整 15 步。相对上次 Torch 默认 Winograd，两种设置的 Torch 输出中，全部 16 层 cache 和 reference write 文件均逐字节相同。每对图像比较校验了初始噪声、reference 三项输入、inner sample、文本与 DINO 条件、四组 position indices、相机及调度器。

为单独变化 generation，在默认 Winograd 的进程中用已有 `--inject-cache` 载入关闭 Winograd 时保存的 16 层 MLX cache，实际 consumer 逐元素通过 `consumer_exact`。注入轮的 live write 来自 Torch，与 Torch 基线的 write 文件 SHA256 相同。此配置用于测量指定 cache 驱动的 generation，在线整段 MLX reference 的数据取自上一阶段。

| 只变化一项 | reference384 峰值 / 超限像素数 | fixed512 峰值 / 超限像素数 |
| --- | ---: | ---: |
| Torch cache 固定，generation 默认 → 关闭 Winograd | 35 / 8 | 66 / 53 |
| generation 关闭 Winograd，Torch → 原批量 MLX cache | 169 / 123 | 48 / 12 |
| generation 关闭 Winograd，Torch → 按行 MLX cache | 114 / 91 | 72 / 18 |
| generation 默认 Winograd，Torch → 按行 MLX cache | 140 / 121 | 28 / 0 |
| 按行 MLX cache 固定，generation 默认 → 关闭 Winograd | 28 / 0 | 114 / 99 |

峰值单位为像素通道级绝对差 /255。超限计数对 12 张图逐像素取三个通道绝对差的最大值。表中全部比较均通过既有的逐步 latent NRMSE ≤ 0.01 与平均像差 ≤ 0.25/255 门槛。完整报告含每步、每图与重点视角的数值。

## 图 11 和图 1/7

- **reference384，图 11，(175,314)**。Torch cache 配默认/关闭 Winograd 的绿色通道为 177/151，按行 MLX cache 对应 38/44，四组的红蓝通道均为 0。同样关闭 Winograd，只换 reference cache，图 11 的峰值为 114，图 5 的峰值为 9。整批最终 latent NRMSE 为 0.004539，单独取第 11 张图对应 latent，该值由第 1 步 0.000177、第 8 步 0.003409 增至第 15 步 0.013442。
- **fixed512，图 1，(208,217)**。Torch cache 配默认/关闭 Winograd 的 RGB 为 (187,192,192)/(152,157,155)，按行 MLX cache 对应 (190,195,195)/(83,86,83)。图 7 的 (207,219) 仅切换 Torch cache 下的 Winograd 就有 66/255 的差异。对四组结果逐像素计算两种 cache 下 Winograd 所造成的有符号 RGB 变化之差，fixed512 峰值为 75（图 1），reference384 为 40（图 11）。两个因素对像素的影响随组合变化。

## 冻结最终 latent 重放 VAE

两组样本各取关闭 Winograd 时 Torch cache 和按行 MLX cache 的 `resident_latents_14.npy`，每份均为 (12,4,64,64) fp16。用原 VAE 在 MPS 上按原顺序缩放、解码并后处理，4 批共 48 张图逐像素匹配完整 capture。随后只将原 fp16 VAE 权重与已缩放的 fp16 输入无损展宽至 fp32，在同一设备解码，输出转回 fp16 进入相同后处理。

| 输入 | fp16 / fp32 解码的配对峰值 | fp16 / fp32 超限像素数 | 同一 latent 换解码精度的最大差 |
| --- | ---: | ---: | ---: |
| reference384 | 114 / 114 | 91 / 91 | 1/255 |
| fixed512 | 72 / 72 | 18 / 19 | 1/255 |

第 15 步保存的 latent 足以复现这些局部峰值。此次扩大 VAE 计算精度未消除超限，VAE 的非线性映射仍可能放大已有的 latent 差异。证据为 `vae-replay/report.json` 和各精度独立保存的 PNG。

## 遮挡回归与下一步

沿用上一阶段的几何配对基线，固定按行 MLX cache 后，在默认 Winograd 的 generation 上，occluded512 相对默认 Torch reference 的 12 图峰值为 **27/255**，图 5/11 为 **17/22**，超限像素为 0。最大逐步 latent NRMSE 为 0.005096，平均像差为 0.05683/255。旧几何的历史 43/255 仍是独立基线。

| 同一份按行 MLX cache，均对默认 Winograd 的 Torch reference | occluded512 | fixed512 | reference384 |
| --- | ---: | ---: | ---: |
| generation 关闭 Winograd（上一阶段） | 23/255 | 109/255 | 133/255 |
| generation 默认 Winograd（本次注入对照） | 27/255 | 28/255 | 140/255 |

R3 保留现有 opt-in，产品默认 reference 为 Torch。下一轮优先定位 reference384 图 11 对哪些 cache 层敏感。可复用当前默认 Winograd 的 28/27/140 三样本对照，冻结 reference384 的 generation，分别将按行 MLX cache 的 **6 个 down 加 1 个 mid**、**9 个 up** 换为 Torch 同名层。两次互补单组替换都用相同噪声及 15 步，核验实际 consumer，比较图 11 的峰值位置和超限像素数。旧几何、性能、峰值内存和最终 GLB 另行验收。

## 证据与复验

候选 venv 的全量宿主测试 93/93 通过，见 `host-suite-03.log`。对阶段证据逐文件复核 648 项，`SHA256SUMS` 自身 SHA256 为 `14d1314667bd11d7e75c61d5cb03a531db3bfc75e468c04e97e1f7eda9e60ac8`，`stage-summary.json` 为 `f15e20d6df25e62012018fcf5fa349bd0cf4bc7401ad6e46eb11813844b8007e`。

证据目录为 `~/Github/hy3d-upgrade-evidence/20261208/r3-winograd-controls/`。测量汇总在 `stage-summary.json`，两个样本的四组相同位置裁切在 `reference384-focus.png`、`fixed512-focus.png`。 `*-controls.json` 和 `*-crossed.json` 含逐图峰值、坐标、超限数、15 步 latent 及所用 capture 路径。每一对的 `comparison.json` 含 12 张图的双方 SHA256。`SHA256SUMS` 覆盖本阶段脚本、作业记录、原始输出和报告。上轮输入与权重出处见[遮挡 reference 的 Metal 精度复验](HANDOFF-r3-occluded512-metal-precision-20261208.md)。

重放时在同一证据父目录下创建新子目录，复制 `replay.py`、`controls.py` 和 `decode_replay.py`。从新目录逐条执行，使用原证据父目录的 `run_checked.py` 和同一把作业锁。每次完整 generation 都使用保存的初始噪声，运行 15 步。

```sh
PY="$HOME/Github/.venvs/hunyuan3d-torch-upgrade/bin/python"
python3 replay.py reference384 torch-off
python3 replay.py fixed512 torch-off
python3 replay.py reference384 rowwise-on
python3 replay.py fixed512 rowwise-on
python3 replay.py occluded512 rowwise-on
for sample in reference384 fixed512
do
  "$PY" controls.py "$sample"
  "$PY" controls.py "$sample" --crossed
done
"$PY" controls.py occluded512 --crossed
python3 ../run_checked.py "$(basename "$PWD")/vae-dtype" env PYTORCH_ENABLE_MPS_FALLBACK=0 "$PY" decode_replay.py
```
