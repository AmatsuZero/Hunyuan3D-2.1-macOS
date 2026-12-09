# R3 reference384 图 11 的分组 cache 对照

2026-12-08，从 `78f7d2e` 接续。固定默认 Winograd 的 MLX fp16 generation，把逐行 MLX reference cache 的 down+mid 或 up 换成 Torch 同名层。两组都缓解了图 11 的原热点，两组的最大误差出现在不同位置，整批都超过 32/255。完整 Torch cache 经同一注入路径精确重现 Torch reference 基线。

## 15 步配对结果

全部指标相对同一份全 Torch cache，由 MLX 在 Metal 上生成 12 张图。峰值和均差的单位为 8 位 RGB 通道值（/255）。超限像素按任一通道绝对差 >32 计数。坐标为从左上角起的零基 `(x,y)`。

| generation 实际使用的 cache | 图 5 峰值 | 图 11 峰值与坐标 | 图 11 / 全批超限像素 | 全批均差 | 全批最大逐步 latent NRMSE |
| --- | ---: | --- | ---: | ---: | ---: |
| 全部 16 层 MLX（上轮端点） | 23 | 140 · (175,313) | 121 / 121 | 0.06850 | 0.008445 |
| 6 个 down + 1 个 mid 用 Torch，其余 9 个 up 用 MLX | 30 | 63 · (365,327) | 8 / 8 | 0.05846 | 0.006720 |
| 9 个 up 用 Torch，其余 7 层用 MLX | 13 | 93 · (217,254) | 105 / 111 | 0.08375 | 0.013496 |
| 全部 16 层 Torch 经相同路径注入 | 0 | 0 · 完全一致 | 0 / 0 | 0 | 0 |

门槛沿用每步整批 latent NRMSE ≤0.01、整批均差 ≤0.25/255、最大差 ≤32/255。down+mid 替换只超出峰值门槛。up 替换同时超出峰值和逐步 latent 门槛，第 13 步起整批 latent NRMSE 超过 0.01；另有 6 个超限像素落在图 3、4、7、8、9。

## 原热点和组合效应

图 11 原峰值 `(175,313)` 的绿色通道，全 Torch、只换 down+mid、只换 up、全 MLX 分别为 **183、187、173、43**。相邻固定点 `(175,314)` 的绿色分别为 **177、183、162、38**，四者红蓝均为 0。两组替换都能把这两个点拉回距离 Torch 15 以内。

对四张图的同一 RGB 通道计算 `全 Torch + 全 MLX − 只换 down+mid − 只换 up`。若两组对该通道的影响可以直接相加，此值为零。`(175,314)` 的绿色结果为 −130，全图绝对值峰值为 **143/255**，位于图 11 的 `(193,294)`，有符号 RGB 为 (−16,−143,−17)。交互绝对值超过 32 的像素共 248 个，其中 245 个在图 11。这里测到的是 **最终输出对两组 cache 的组合敏感性**，具体运算层和去噪步仍待定位。停止细分 cache 层。

图 11 的第 4 → 第 5 步 latent NRMSE，全 MLX 为 0.001430 → 0.003956，只换 down+mid 为 0.003254 → 0.005947，只换 up 为 **0.003199 → 0.016811**。三组图 11 的最终 latent NRMSE 依次为 0.019286、0.016875、0.035319。上述为单视角诊断值，验收表使用每步整批指标。

## 输入、消费端和阳性对照

- 复用重新建立的 `shape_mps_demo.glb` 几何条件、6 个相机视角、384 参考图、512 输出和 15 步 UniPC。三次新任务均复用候选 venv、1 GiB MLX 缓存限额、TF32 开启、MPS fallback 关闭。队列运行和等待数均为 0，预检未发现其他推理进程，三个 GPU 作业串行完成。
- 真实 paint checkpoint SHA256 为 `675a1b5cd0098b2002637c443946529c03c5cd54427f40245263350feb3dd5b8`，reference sample 为 `ae4870a7dd55e25a3a49dcad05f479ebfb24fecfa83413413c7ee0973dd48f89`，初始噪声为 `925e9a05002409d327ec0bee2114bd9cad1e729971990b15797d8daa1dda10f2`。全部 15 项冻结输入在四个端点一致；各次运行的检查涵盖四组 position indices、调度器配置、timesteps、sigmas 和相机。
- Torch cache 来自 `reference384-torch/`，MLX cache 来自 `reference384-optin/` 的 fp32 reference，启用了 `HUNYUAN_MLX_REFERENCE_ROWWISE_LINEAR2=1` 并关闭 reference 生产时的 Winograd。每组的 16 个源张量均为 fp16，两个源集合的形状、命名和双方 SHA256 已逐层记录。用上一阶段的 `reference384-rowwise-on` 作为默认 generation 的全 MLX cache 端点，16 个文件与生产端相同。
- 每个新进程均执行 live Torch reference write，然后替换指定的 cache。记录了注入清单哈希、实际消费端的 `consumer_exact`、每层来源及实际保存的 16 个张量哈希。三次的 live write 全部匹配 Torch 基线。上轮 MLX producer 的 16 层最差 NRMSE 与 write NRMSE 为 0.003832 与 0.010410，工程门槛分别为 0.01 和 0.03。
- 全 Torch 回填与旧 Torch 基线共有 **76 个文件 SHA256 相同**，包括 12 张 PNG、15 个整批 latent、15 个 noise prediction、15 个送入 scheduler 的 model output，以及 19 个 cache/write 和首步文件。该对照验证了通过本次注入路径可以重现原始基线。

## 证据与复验

证据目录为 `~/Github/hy3d-upgrade-evidence/20261208/r3-reference384-cache-groups/`。汇总为 `stage-summary.json`，逐图逐步数据在 `measurement/measurement.json`，相同位置的 4 倍裁切在 `measurement/focus.png`。每组的原始 capture、日志、精确 argv、CPU 审计和独立对比均在同目录，`*-vs-torch/outliers_11.npz` 保留所有超限坐标和双方 RGB。93 项宿主测试通过，375 项文件哈希回读通过。汇总 SHA256 为 `ca0089ae835f7200ed2bcb56c685fcc79f933c59124e933f55bf4ef26305c586`，`SHA256SUMS` 的 SHA256 为 `03a18197b5da1ea2e1ec528bde925c4e8ca3f910787ade9937e29e739eda9f60`。

在同一证据父目录下新建目录并复制本轮的 `replay.py`、`verify.py`、`measure.py`、`close_stage.py`。从新目录执行以下命令。脚本按相对位置找到原始输入、上一轮端点和共享作业锁。`replay.py` 继承上轮的精确 argv，只调整注入、输出及 trace 路径。

```bash
set -e
PY="$HOME/Github/.venvs/hunyuan3d-torch-upgrade/bin/python"
stage="$PWD"
for group in torch-down-mid torch-up torch-all
do
  "$PY" replay.py "$group"
  "$PY" verify.py "$group"
done
"$PY" measure.py --output measurement
(
  cd "$HOME/Github/hy3d-torch-upgrade"
  "$PY" "$stage/../run_checked.py" "$(basename "$stage")/host-suite" \
    env PYTORCH_ENABLE_MPS_FALLBACK=0 "$PY" -m unittest discover -s tests
)
"$PY" close_stage.py
shasum -a 256 -c --quiet SHA256SUMS
```

## 下一步

取全 Torch 的第 4 步输出 `resident_latents_3.npy`，固定同一组条件与 timestep 732，在第 5 步四组 cache 上分别重放 UNet noise prediction 与 CFG。先核对全 Torch 的重放与原 trace，再比较图 11 对应的预测；若重放 UniPC 更新，需一起恢复前四步的调度器历史。这项对照可以检验第 5 步观察到的放大有多少来自当步 cache，并与前序 latent 的累积影响分开。R3 继续保留 opt-in，默认 reference 使用 Torch；旧白模遮挡的历史 43/255 仍待原几何复验。
