# Paint：current-source 精确双样本真机回放（2027-01-01）

**Verified**：在同一份 current-source Paint 构建上，iPhone 16 Pro Max 完成 Aloe 与 Robot 两个新 UUID 回放。两例均返回 `success/completed`，完成 45 个 CFG 分支、12 张解码视图、结构/几何/UV/内嵌像素/coverage 检查；无 memory warning，释放后的 MLX cache 为 `0`。这证明本轮设备安装、完整回放、原子产物发布和 CPU 核验链路可重建。

| 样本 | 轨迹通过 | 首个失败 | 最大 NRMSE | 最低 cosine | final latent NRMSE | coverage IoU | atlas | XNU 峰值 MiB | MLX 峰值 MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Aloe | 66/75 | `guided_10` | 0.0246581501 | 0.9996959717 | 0.0104991832 | 0.9999980943 | 通过 | 2650.9552 | 2341.5497 |
| Robot | 38/75 | `guided_4` | 0.0646693287 | 0.9979096587 | 0.0215022682 | 0.9999995460 | 失败 | 2656.3769 | 2341.5497 |

**Verified**：本轮输出与旧手机 current-source 基线逐项回读。Aloe、Robot 的 `conditions.safetensors` 均为 27/27 个 tensor payload exact，`trajectory.safetensors` 均为 47/47，`diffusion-output.safetensors` 均为 2/2。四类最终导出文件（`albedo.rgb8`、`material.rgb8`、`coverage.u8`、`paint.glb`）两例均逐字节相同。这个结果把输入条件、轨迹和导出文件的复现边界固定下来，但不等于嵌入库哈希就是运行时实际选库的证明。

**Documented**：App 的 Swift 源码是 `773e44f`，对应的 [PR #114](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/pull/114) 只改 Metal 构建脚本和研究文档。两处嵌入的 metallib 文件均与本轮 iphoneos 精确编译产物的 SHA-256 一致，完整摘要见 JSON。

**Verified**：Robot 的后台 watcher 与手动 CPU 核验生成了两份 `acceptance.json`。两份的 `acceptance.json`、`engine.json` 和 `resources.json` 逐字节一致；报告按 `validation-watch/validation.log` 指向的 `validation-iZ8tDVzV` 作为 canonical 记录，另一份原件仍保留，没有覆盖或删除。

**Documented**：[逐项 JSON](80-paint-precise-iphone-pair-20270101.json)。原始设备回放、输出、遥测、日志、`SHA256SUMS`、两份 Robot 核验和确定性摘要脚本均保存在本机 `experiments/apple-mobile-runtime/evidence/paint-groupnorm-isolation-20270101-f9d226c9-a9c0-423d-9424-c826e1ed6259/`。报告不包含设备标识、签名细节或 provisioning profile。

**Blocked**：严格双样本门槛仍未通过（每项 trajectory NRMSE ≤ `0.01`、cosine ≥ `0.9999`，并要求 final latent、图集和导出门槛）。Aloe 从 `guided_10` 开始漂移，Robot 从 `guided_4` 开始漂移，Robot 的 albedo/material MAE 为 `1.1265583` / `1.4301929`。因此 Issue #13 与 Milestone #8 不能因本轮关闭；下一步继续做冻结条件的设备端 trajectory probe，区分输入条件偏差和设备去噪偏差。

交叉参考：[研究 #76](76-paint-current-source-paired-device-replay-20270101.md)、[研究 #79](79-paint-layernorm-metal-precision-20270101.md) 和 [Issue #13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13)。
