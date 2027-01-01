# Paint：关闭 Winograd 的冻结 conv1 路径对照（2027-01-01）

**Verified**：使用 [#83 的同一批冻结 FP16 操作数](83-paint-conv1-isolated-replay-20270101.md)，对 macOS 和 iPhone 16 Pro Max 分别在进程启动时设 `MLX_CONV_WINOGRAD=0`。iPhone 复用 #83 的签名 App，不重新打包；Aloe、Robot 各用新 UUID，输入从 App 容器回读校验 SHA-256。两次均完成 `conv1_start → conv1_end → released`，未收到内存告警，释放后 MLX cache 为 0。

| 样本 | Mac 对 iPhone：`pre_bias` 位差 | Mac 对 iPhone：`conv1` 位差 | iPhone 默认对关闭：`pre_bias` NRMSE |
| --- | ---: | ---: | ---: |
| Aloe | 0 / 15,728,640 | 0 / 15,728,640 | 0.00222430 |
| Robot | 0 / 15,728,640 | 0 / 15,728,640 | 0.00368618 |

**Verified**：该开关在 iPhone 上改变了输出；两端都关闭时，两个张量均逐位一致。仅关闭 Mac 时，对默认 iPhone 的 `pre_bias` NRMSE 升至 0.00222431 / 0.00368623，远大于两端默认的 0.00010118 / 0.00016241。不能用只改一端的试验判定这个分支是否具有跨平台一致性。

**Documented**：固定构建使用的 MLX 源码包含 `MLX_CONV_WINOGRAD` 分派条件；禁用后，此形状符合专用隐式 GEMM 的通道条件。以上是进程开关的实测输出加源码检查；尚未用 GPU capture 直接记录 kernel 名称或运行时 metallib 加载路径。新增 [CPU 对照工具](../../../Hunyuan3DKit/fixtures/compare_paint_conv1.py)，`--require-bitwise` 在任一张量有位差时退出 1。见 [双样本 JSON](84-paint-conv1-winograd-parity-20270101.json) 中的输入/输出 SHA-256、回放 UUID 和证据目录。

**Verified**：关闭 Winograd 的 Mac 冻结条件 15 步回放对原 Python Quality 门槛仍不通过：Aloe 73/75（最大 NRMSE 0.01634），Robot 64/75（0.02801）。孤立算子的一致性不足以把关闭 Winograd 当作全局修复。

**Verified**：用同一份 FP16 输入/权重，在卷积输出采样点上以 FP64 直接累加作独立参考。关闭 Winograd 的 Mac 和 iPhone 采样输出逐位一致，且更接近该参考：Aloe 的 NRMSE 为 `0.00020801`，默认路径为 `0.00232285` / `0.00232278`；Robot 为 `0.00020692`，默认路径为 `0.00384903` / `0.00384877`。这证明关闭 Winograd 改变了数值误差形态，但 Python Quality 基准本身来自默认 MLX 路径，因此不能把 FP64 接近度直接转换为项目验收通过。

**Blocked**：#13 仍需两例完整轨迹、最终 latent、PBR 和导出均过门槛；#15/#16 等待对应设备。默认 Paint、q8 opt-in、macOS 默认推理入口、iOS 17.0 下限均未改动。
