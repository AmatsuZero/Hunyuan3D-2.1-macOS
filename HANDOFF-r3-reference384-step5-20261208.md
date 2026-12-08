# R3 reference384 第 5 步的同输入重放

2026-12-08，起点 `34acf8e`。上轮只给 up 的 9 层换上 Torch cache 后，图 11 的 latent NRMSE 在第 4 → 5 步从 0.003199 升至 0.016811。本轮冻结第 4 步输出，在同一 timestep 732 比较四组 cache。图 11 的跳变主要随传入 UNet 的 latent 出现。只在第 5 步替换 cache，对该步输出 latent 的影响约为 0.0007。

## 同输入比较

下表固定全 Torch cache 轨迹的第 4 步 latent、前四步 UniPC 历史、几何和所有非 reference 条件。每次都使用 MLX fp16 generation 与默认 Winograd。每个 NRMSE 的分母是同一项在全 Torch cache 对照中的 L2 范数。图 5/11 指更新后 latent 的第 5/11 号样本，零基编号。

| 第 5 步消费的 cache | 整批 UNet 预测 | 图 11 CFG 输出 | 图 11 更新后 latent | 图 5 更新后 latent |
| --- | ---: | ---: | ---: | ---: |
| 全部 Torch | 0 | 0 | 0 | 0 |
| 仅 down+mid 的 7 层用 Torch | 0.000672 | 0.004849 | 0.000705 | 0.000778 |
| 仅 up 的 9 层用 Torch | 0.000699 | 0.004744 | 0.000697 | 0.000810 |
| 全部 MLX | 0.000717 | 0.004724 | 0.000704 | 0.000812 |

同一 latent 下，三个候选对图 11 的无条件预测均与全 Torch cache 逐元素一致。只对 up 用 Torch 时，图 11 的 reference/full 条件分支预测 NRMSE 为 0.000890/0.000841。生产路径的三分支批次索引分别为 11、23、35。

## 偏差从哪里进入第 5 步

将「只对 up 用 Torch」的轨迹和全 Torch cache 轨迹交叉。下表第一行仅在本步换 cache，第二行改变前四步形成的 latent 与求解器状态，第三行两者都改变。UNet 及 CFG 只读取当步模型输入和 cache，前四步求解器内部状态另用于 latent 更新。

| 相对全 Torch cache 轨迹的变化 | 图 11 无条件预测 | 图 11 CFG | 图 11 更新后 latent |
| --- | ---: | ---: | ---: |
| 只换当步 cache | 0 | 0.004744 | 0.000697 |
| 只带入另一条轨迹的 latent 与历史，当步用全 Torch cache | 0.046089 | 0.128573 | 0.016694 |
| 两者都换，重现原轨迹 | 0.046089 | 0.129397 | 0.016811 |

同一分母下，四组合有符号张量交互的相对 L2 为 CFG 0.006878、latent 0.001012。各项是向量范数，不能直接相加分摊比例。

单独重放 UniPC，分别选取两条原轨迹保存的第 5 步 CFG 输出和前四步求解器状态（含输入 latent）。两条原轨迹的更新都与对应记录逐字节相同。

| 送入第 5 步更新的 CFG / 求解器状态 | 图 11 更新后 latent NRMSE |
| --- | ---: |
| 只换已生成的 CFG，沿用全 Torch 轨迹的输入 latent 和求解器历史 | 0.017543 |
| 保留全 Torch 轨迹的 CFG，只换输入 latent 和求解器历史 | 0.001176 |
| CFG 和历史均取只对 up 用 Torch 的轨迹 | 0.016811 |

在本例中，较大的差异已出现在 UNet 对前一步 latent 的预测，经 CFG 进入调度器。固定当步全 Torch cache，只改变传入的 latent，图 11 无条件/reference/full 三分支的预测 NRMSE 分别为 0.046089、0.016753、0.018479。该视角的有效 guidance 系数为 6；在舍入前，CFG 差向量可写为 `−5 × Δuncond + 6 × Δfull`。以原 CFG 范数归一，两项各为 0.216018 和 0.104225，部分抵消。与实际 fp16 CFG 差向量相比，该表达式的残差为 0.000223。

## 复验边界与证据

- 真实 checkpoint SHA256 为 `675a1b5cd0098b2002637c443946529c03c5cd54427f40245263350feb3dd5b8`，冻结的 `reference384-torch/resident-trace/resident_latents_3.npy` 为 `96b976ae81de2fab3b257d052c767f9e2ca07ab7cf302fc33cdf96e271a5f086`。四组各核对 43 项已封存文件，包括 15 项冻结输入和 16 层 cache。
- 每组都从原噪声和保存的前四步 CFG 依次恢复 MLX UniPC，四次中间 latent 均逐字节复现。8 次 UNet 调用分别核验实际消费缓存的 16 层，完整生成输入保存在 `runs-02/sample-{TT,TM,MT,MM}.npy`。TT 为全 Torch cache，TM 为仅 down+mid 用 Torch，MT 为仅 up 用 Torch，MM 为全 MLX cache。
- 四组各自带入原轨迹的第 4 步 latent 和原 cache 后，第 5 步的 UNet 预测、CFG 和更新后 latent 共 12 个文件与原始 15 步 capture 的 SHA256 相同。所有跨组结果均使用保存的原权重、候选 venv、1 GiB MLX 缓存和关闭 MPS fallback 的环境。作业记录含队列、进程、完整环境参数与起止时间。
- 首次尝试 `replay-01` 在 UNet 重放前停止。探针把外层 Diffusers 导出的 sigma 与实际驻留 MLX UniPC 的 sigma 做了逐位相等检查，两者最大绝对差 0.000015259。更正后的探针分别记录两份 sigma，用原驻留 MLX 的逐步输出校验历史与更新。
- 本阶段度量止于第 5 步。15 步图像峰值门槛仍为 32/255，上一阶段 reference384 全 MLX cache 为 140/255。默认 reference 使用 Torch，旧白模的遮挡图像结果 43/255 单独保留。

证据目录为 `~/Github/hy3d-upgrade-evidence/20261208/r3-reference384-step5/`。在同一机器执行 `bash repeat.sh` 即可在新目录重放并验证，复用共享 GPU 作业锁。入口见 `replay_step.py`，8 组结果和输入哈希见 `runs-02/replay.json` 与 `measurement.json`，求解器交叉结果见 `solver/scheduler.json`。宿主测试 93/93 通过。49 项文件哈希已回读，`stage-summary.json` 与 `SHA256SUMS` 自身 SHA256 分别为 `098c2a4e142947243353b6ae8c0f48a696f9cf4a3b9ddaea0d81aa7eba7a2b49` 和 `c400165730aae3889cb8157bf5d9bee3e2ec51e17fa3700b24a9c3fcc3ecaec9`。

已在新证据目录 `r3-reference384-step5-repeat.ntpMcK/` 独立执行上述重放命令，两轮的 24 个 UNet/CFG/latent 输出、4 个完整模型输入和 4 个调度器交叉输出共 32 项 SHA256 一致。复跑的 47 项证据哈希回读通过，清单 SHA256 为 `986976967ed97bc4c30ca4cf9f4ccc1e6b3ee202e7e83a0e8d9d5132d1028b2e`。

## 下一步

固定 timestep 732 与全 Torch cache，将本次已保存的 `sample-TT.npy` 和 `sample-MT.npy` 送入同一 UNet。先读取图 11 无条件分支的 `conv_in`、各 down block 和 mid 的激活，沿输出方向检查第一次显著放大出现在哪个 block。两次带探针的最终预测须分别与本轮 `history-TT_cache-TT/noise.npy` 和 `history-MT_cache-TT/noise.npy` 逐字节吻合。该对照用于定位传入 latent 在当步的放大位置，前四步产生差异的来源仍待分步验证。
