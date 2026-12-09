# R3 遮挡 reference 的 Metal 精度复验

只将 fp32 MLX reference 的 `time_embedding.linear_2` 按行执行，新几何上的 occluded512 通过 16 层 cache、write 和 15 步筛查，图像峰值为 23/255。fixed512 与 reference384 的峰值分别为 109/255 和 133/255，超出 32/255 门槛。该模式通过 `HUNYUAN_MLX_REFERENCE_ROWWISE_LINEAR2=1` 显式启用。

2026-12-08，起点为 `codex/torch-mps-upgrade@c9d4882`。证据根目录为 `~/Github/hy3d-upgrade-evidence/20261208/`。使用候选 venv、Apple M5 Pro（48 GiB）、macOS 27.2.1（26B131）、Torch 2.14.1、MLX 0.32.4。GPU 作业串行，队列、活跃进程、起止时间、参数及退出状态保存在每轮的 `*.run.json`，日志保存在同名 `*.log`。

## 恢复的输入

旧 capture 和 trace 的原文件未在本机常用资产路径、模型缓存、临时目录及挂载卷中找到。旧会话保留了直接探针和遮挡坐标。用仓库中 SHA256 一致的 `assets/demo.png`，在 512 图像上绘制白色矩形 `(192, 128, 320, 384)`，再用真实 Torch/MPS fp16 VAE 和历史固定 posterior 噪声重建 reference。下表的四个 SHA256 均与交接相符。

| 文件 | SHA256 |
| --- | --- |
| paint UNet checkpoint | `675a1b5cd0098b2002637c443946529c03c5cd54427f40245263350feb3dd5b8` |
| `reference_sample.npy` | `b5e9fb3634c1568ae8060365bc6380696af5426819b26c8f7ba7c7aaa6182828` |
| `reference_timestep.npy` | `867f503d3215fde7cde441e502ae50aa8666855541d12f7fe9611319a618b982` |
| `reference_encoder_hidden_states.npy` | `3dafa5985144fc2c79c2049efbb4c02cdd9875878629af58506ba7c52499ecf3` |

`restore_reference.py` 和 `frozen-reference/inputs.json` 记录重建过程。`verify_real_forward.py` 在真实 MLX reference 前向的两个 Linear 上取输入和输出，四个数组与直接探针逐元素一致，见 `trace-rebuilt/trace.json`。旧脚本从会话 `01a17b5b-e16d-7ae0-8a79-ed67ece02ec0` 的补丁中提取，原文件 SHA256 为 `d8a1704e62f3ce237b136ef6479e3f19f21b0e4ce76889bf64e9e5f80b1608d4`。`replay_archived.py` 只重绑定 trace 和输出目录，执行该脚本的所有断言。历史 stdout 在 `recovery-session/`，本次输出在 `linear-archived/`。

## 两个 Linear

两轮均加载 686 个映射权重，两个 Linear 的 weight 和 bias 均与 checkpoint 转为 fp32 后逐元素一致。输入分别冻结为 `b3c37306…de1308` 和 `60ebfa8c…668925`，都是 `(3,1280)` 的 fp32 张量。每次启动一个新进程，单独改变 `MLX_ENABLE_TF32`。NRMSE 的分母为相同输入在 Torch CPU fp32 上的输出范数。

| 层 | MLX CPU nn.Linear | Metal TF32=1 | Metal TF32=0 |
| --- | ---: | ---: | ---: |
| `time_embedding.linear_2` | exact | 0.000272962738 | 0.000000429422 |
| `down_0_resnet_0.time_emb_proj` | exact | 0.000374452244 | 0.000000662887 |

Metal 上的 `nn.Linear`、`matmul+bias`、`mx.addmm` 在各自精度设置内给出相同数组。MLX CPU 的显式 matmul+bias 分别为 `1.280e-7` 和 `3.579e-7`，CPU 的 addmm 与 Torch exact。全部输出在 `linear-default/`、`linear-tf32-off/`。

`capture_kernel.py` 在新进程内从第一次 Metal 调用开始捕获，每个 capture 只计算一个真实 addmm，并逐元素核对相应直接探针的结果。默认策略下，`kernel-on-l2/` 记录了 `steel_gemm_fused_nax_nt_float32_float32`，`kernel-on-proj/` 记录了 `steel_gemm_splitk_nax_nt_float32_float32` 和 split-K accumulation。关闭 TF32 的两份 capture 中均可读到 `steel_gemm_splitk_accum_float32_float32_axbpy`。这些结果定位到 M5 Pro 上可控的 Metal 矩阵计算路径。硬件内部乘积与累加的有效位数未单独测量。

## 16 层 cache 和 reference write

用上述三份输入，Torch/MPS fp16 reference 作对照。两次 MLX reference 均为 fp32，generation 的 consumer 边界均转回 fp16，`HUNYUAN_MLX_DISABLE_WINOGRAD=1` 和 `MLX_CONV_WINOGRAD_WORKING_SET=1` 均显式生效。真实调用走 `MLXDispatchUNet.reference_forward_mlx`。只在 reference 进程切换精度策略，因此差异可包含该前向中的其他 fp32 算子。

| reference 设置 | 最差 cache NRMSE | write NRMSE | 既有门槛 |
| --- | ---: | ---: | --- |
| TF32=1 | 0.007406031 | 0.013201041 | 通过 |
| TF32=0 | 0.007032477 | 0.012230078 | 通过 |

16 层 NRMSE 均下降，最差层仍为 `up_2_2_0`。两个报告均经 `validate_mlx_reference_report.py` 验证，门槛分别为 0.01、0.03。三个目录 `cache-torch/`、`cache-historical/`、`cache-fp32/` 各自包含全部 16 层和 write 数组。`cache-default/` 为核对 Winograd 工作集开关前的额外诊断，以 `cache-historical/` 作为正式对照。

## 15 步图像的输入合同

旧的 `shape_quality.glb` 未找回。此次使用 `origin/macos-shape-baseline:artifacts/shape_mps_demo.glb`，来自同一张 demo 图，SHA256 为 `28743356bd4b189526114419d2dc80f5a6d0ff6feb04849fb0b539c76eaf627a`。六组新 normal/position 图及哈希在 `fixtures-occluded/fixtures.json`。初始噪声用旧 venv 的 Torch 2.5.1 CPU generator 重建，`(12,4,64,64)`、float16，SHA256 与历史 `925e9a05002409d327ec0bee2114bd9cad1e729971990b15797d8daa1dda10f2` 一致。此次图像指标归入新几何配对基线。历史 43/255 使用旧白模、默认 Winograd 的 Torch reference 对照。

使用原 15 步 UniPC、6 视角、guidance 3、reference 和 MVA scale 1、fp16 generation、1 GiB MLX 空闲缓存、MPS fallback 关闭。沿用 bundle-backed DINO projector 和模型目录中的 macOS reference processor（SHA256 `a3f7c70e187d442836b51b0db40c96e4c9f12a66316d96a61b698de6e0a91088`）。`capture_generation.py` 经原始 capture 入口使用模型自带 learned text embeddings。两组 MLX cache 在独立 reference 进程中产生，再经已有 `--inject-cache` 传入同精度、同 Winograd 设置的 generation；检查 `consumer_exact`。注入轮的 live write 来自 Torch，表中 MLX write 取自前一阶段独立 reference 前向。

## 遮挡图像与局部修正

输入舍入实验保持 Torch CPU fp32 Linear 及其权重不变。只把激活的 23 个显式小数位截为 10 位，结果相对原生 Metal 的 NRMSE 分别为 `2.957e-7`、`6.747e-7`；用 nearest-even 舍入则为 `2.477e-4`、`4.694e-4`。两层权重来自 fp16，均能用 10 位小数精确表示。这个 CPU 模型支持输入截断主导本样本的局部差异，剩余误差仍可含规约顺序和累加舍入。见 `cpu-input-{rounding,truncation}/summary.json`。

保留 TF32 默认设置，只把选定的 Linear 按输入行调用。每行仍用同一 MLX 层、原 weight/bias、同一 Metal 设备。两个独立局部 oracle NRMSE 分别为 `3.196e-7` 和 `6.820e-7`。完整 reference 分两次改动，先只改时间嵌入第二层，再额外改第一个 ResNet 的投影。按行调用单层后最差 cache NRMSE 为 `0.003627895`（`down_1_0_0`），write 为 `0.011811593`；两层都改时分别为 `0.005108883`、`0.012323369`。两组均通过原验证器。两次真实在线 15 步使用各自的 MLX reference 前向，生成端保持相同，在线 16 层及 write 对各自独立重放的 17 个文件全部 exact。

下表每行都是此次同几何、同噪声、同 reference 输入的 12 图配对。主对照沿用历史定义（Torch reference、默认 Winograd）；末列另与关闭 Winograd 的 Torch reference 对照。逐步 latent 门槛为 0.01，像素平均差为 0.25/255，最大差为 32/255。图 5/11 单列对主对照的绝对最大差。

| MLX reference 策略 | 最大 latent NRMSE | 12 图均差 /255 | 12 图峰值 /255 | 图 5 / 图 11 | 同 Winograd 峰值 /255 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF32=1，原批量 Linear | 0.004559 | 0.07200 | 26 | 13 / 24 | 37 |
| 仅 reference 进程 TF32=0 | 0.005624 | 0.08029 | **51** | 21 / 51 | **37** |
| 仅 `time_embedding.linear_2` 按行 | 0.004106 | 0.04799 | **23** | **13 / 23** | **27** |
| 再将首个 `time_emb_proj` 按行 | 0.003970 | 0.05900 | 23 | 16 / 23 | 18 |

整段 reference 禁用 TF32 时，图 11 在 `(298,253)` 达到 51/255，21 个像素超过 32。只改时间嵌入第二层后，图 5 的峰值在 `(318,314)`、图 11 在 `(318,313)`，两图超限像素均为 0。两侧均关闭 Winograd 时，该单层策略对应的图 5/11 为 5/27。额外对照中，仅切换生成端 Winograd、两端均用 Torch reference 时，12 图峰值为 18/255。

此次保留单层 opt-in。它改动范围较小，遮挡样本的最差 cache、write 和主对照平均像素差均优于两层一起改，两种策略的主对照峰值同为 23/255。新开关 `HUNYUAN_MLX_REFERENCE_ROWWISE_LINEAR2=1` 随现有 `HUNYUAN_MLX_REFERENCE_FORWARD=1`、`HUNYUAN_MLX_REFERENCE_FP32=1` 使用。保留 `MLX_ENABLE_TF32=1`、fp16 generation 和既有 Winograd opt-in。默认使用 Torch reference。

每项比较的 `comparison.json` 含 15 个 latent NRMSE、每图均差、峰值、坐标、超限像素数和两端 PNG 的 SHA256，附图 5/11 的绝对差和 outlier 坐标/RGB。主对照目录为 `image-{baseline,corrected,rowwise-l2,rowwise-both}/`，同 Winograd 对照目录为 `matched-{baseline,corrected,rowwise-l2,rowwise-both}/`。这里 `corrected` 是整段 reference 禁用 TF32 的实验目录名。

## 正式 opt-in 的跨输入验证

三组均以当次同一批冻结条件的 Torch/MPS fp16 reference 为主对照。两侧都用 512×512 的 MLX fp16 generation，主对照侧使用默认 Winograd，候选侧关闭 Winograd。每组另起进程生成 Torch 和 MLX 结果。表内 cache 为 16 层中最差 NRMSE。超限像素按单图每个位置的最大 RGB 通道差统计，再对 12 图求和。

| 输入 | cache / write NRMSE | 15 步最大 latent NRMSE | 12 图均差 /255 | 12 图峰值 /255 | 图 5 / 图 11 | 超过 32 的像素 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| occluded512 | 0.003628 / 0.011812 | 0.004106 | 0.04799 | 23 | 13 / 23 | 0 |
| fixed512 | 0.003698 / 0.010759 | 0.006125 | 0.05134 | 109 | 31 / 23 | 86 |
| reference384 | 0.003832 / 0.010410 | 0.006846 | 0.05848 | 133 | 23 / 133 | 116 |

`fixed512` 的峰值位于图 1 的 (208,217)，图 1、3、7、9 分别有 32、5、23、26 个超限像素。`reference384` 的 116 个超限像素都在图 11，峰值位于 (175,314)。这两组的 cache/write 验证器均返回 0。三组均满足逐步 latent 和平均像差要求，遮挡组通过完整探索性门槛。

正式 opt-in 在遮挡组上与诊断实现的 12 张 PNG、16 层 cache 和 write 的文件 SHA256 全部相同。正式路径也与独立 reference 重放的 17 个张量文件相同。同一实例连续两次请求得到 12 张相同图像，最大像素差为 0，reference cache 相同。记录见 `formal-repeat-equivalence.json` 和 `optin-occluded-repeat/capture.json`。

两组超限样本各补跑一次相同的 MLX reference，只将 `HUNYUAN_MLX_REFERENCE_ROWWISE_LINEAR2` 从 1 改为 0。下表前两列均相对该样本同一个 Torch reference。末列直接比较两份 MLX 输出，对照两侧仅有 Linear 调用方式不同。

| 样本 | 原批量峰值 /255 | 单层按行峰值 /255 | MLX 按行与批量之间峰值 /255 |
| --- | ---: | ---: | ---: |
| fixed512 | 89（图 7） | 109（图 1） | 24（图 1） |
| reference384 | 180（图 11） | 133（图 11） | 89（图 11） |

两个样本在原批量路径上就超限。打开开关后，fixed512 的超限像素由 81 个增至 86 个，reference384 由 131 个降至 116 个。位于 `{fixed512,reference384}-batch-images/`、`{fixed512,reference384}-switch-only/` 的报告保留对应峰值坐标与两端 PNG 哈希。

## 交接与下一步

候选 venv 的全量宿主测试通过 93/93，见 `release-host-suite.log`。冻结输入、每层和每图指标、运行条件汇总在 `stage-summary.json`，SHA256 为 `505f27baa4f46c6f2dc2259e51ad9e4186be899411aa00eeadb0cd288abcb24e`。主要脚本、输入、报告和图像共 438 个文件经 `shasum -a 256 -c SHA256SUMS` 回读，清单 SHA256 为 `441f6e194be09233e99d43840f452e468750ad8774eaebf3595521992ccd9e96`。

下一次先复用 `reference384-torch/` 的冻结条件，补跑 **Torch reference + generation 关闭 Winograd**。用这组数据分别对比现有 Torch 默认 Winograd、MLX 批量、MLX 按行的 15 步 latent 与图 11，重点坐标为 (175,314)。然后对 fixed512 的图 1/7 做同样检查。这样可以估计 generation 的 Winograd 策略和 reference 条件各自对超限的影响。旧几何 43/255 需要原白模或其 normal/position fixtures 才能复验。整体性能、峰值内存和最终 GLB 的验收仍待进行。

## 复验命令

在隔离 worktree 中设置 `PY` 为候选环境的 Python，`MODEL` 为恢复的 `hunyuan3d-paintpbr-v2-1` 目录，`RUN` 为新证据目录。以下命令依次执行。命令使用证据目录中的 `run_checked.py`，在每个 GPU 作业前检查 ComfyUI 队列与活跃推理，并为本轮作业加互斥锁。

```sh
PY="$HOME/Github/.venvs/hunyuan3d-torch-upgrade/bin/python"
MODEL="$HOME/Github/hunyuan3d-artifacts/Hunyuan3D-2.1-modelscope/hunyuan3d-paintpbr-v2-1"
E="$HOME/Github/hy3d-upgrade-evidence/20261208"
RUN=$(mktemp -d "$E/replay.XXXXXXXX")
export PYTORCH_ENABLE_MPS_FALLBACK=0
python3 "$E/run_checked.py" "${RUN##*/}-restore" "$PY" tools/quality_demo/restore_occluded512_reference.py --model-dir "$MODEL" --output "$RUN/frozen"
python3 "$E/run_checked.py" "${RUN##*/}-on" env MLX_ENABLE_TF32=1 "$PY" tools/quality_demo/probe_reference_linear.py \
  --checkpoint "$MODEL/unet/diffusion_pytorch_model.bin" --output "$RUN/linear-on"
python3 "$E/run_checked.py" "${RUN##*/}-off" env MLX_ENABLE_TF32=0 "$PY" tools/quality_demo/probe_reference_linear.py \
  --checkpoint "$MODEL/unet/diffusion_pytorch_model.bin" --frozen "$RUN/linear-on" --output "$RUN/linear-off"
```

`generation-commands.json`、`rowwise-generation-commands.json` 和 `optin-commands.json` 保留完整运行参数。重放时使用新的作业名和输出目录。工程 cache 验证器读取独立 capture 的 `capture.json`。15 步图像和双 Winograd 对照用 `compare_images.py` 在同一组冻结条件上核验。
