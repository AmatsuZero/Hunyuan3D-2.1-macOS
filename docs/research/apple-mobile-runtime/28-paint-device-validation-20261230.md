# Paint Engine iPhone 16 Pro Max 验收记录（2026-12-30）

状态：**Verified（Robot + Aloe，双样本）**。本页只记录本轮新 UUID 的原始现场，不复用历史回执。

## 运行身份

- 设备：iPhone 16 Pro Max（`iPhone17,2`）
- 系统：iOS `27.3.1`
- 连接：USB / CoreDevice
- App：`org.hunyuan3d.experiments.MemoryProbe.personal`
- 运行 UUID：`6C2E36DD-AFDC-47E1-8EFE-69C95C40B3E2`
- 模式：`--probe-paint-engine`
- 样本：Robot
- 模型资产目录：`Documents/paint-assets-BC960B81-1560-4824-A6A7-235C6CEC8087`

## 新 fixture

fixture 来源于已保存的 Robot 输入，复制到本轮独立证据目录后重写 `assets.json` 为设备 Documents 相对路径。原始输入不改写。

本地目录：

```text
experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-robot/
```

fixture 中每个文件的字节数与 SHA-256 见同目录的 `fixture-manifest.json`。设备上传目标为：

```text
Documents/paint-engine-6C2E36DD-AFDC-47E1-8EFE-69C95C40B3E2/fixture
```

## 已验证现场

- **Verified**：新 UUID 目录成功上传，`fixture` 目录已在设备容器中出现。
- **Verified**：启动命令成功返回，App 前台显示 `Running Paint validation`。
- **Verified**：运行中 telemetry 持续增长，约 5 分钟采样到 `physFootprintMiB≈1,190.7`、`osProcAvailableMiB≈4,953.3`，热状态为 `serious`，MLX active 约 `1.21 GiB`。
- **Documented**：运行中对追加写入的 `telemetry.jsonl` 做在线复制时，CoreDevice 报 `peer closed the file service data channel`。这是并发读取限制，不能作为任务失败。终态后再整体回读。
- **Verified**：终态 `receipt.json` 为 `{"status":"success","reason":"completed"}`。最终 telemetry 共 22,358 行，端到端耗时 `1,075.483 s`。
- **Verified**：XNU `phys_footprint` 峰值 `2,631.424 MiB`，最低 `os_proc_available_memory` `3,511.920 MiB`。最高 MLX active `2,455,292,812` bytes，最高 MLX cache `268,435,592` bytes。最终释放后 footprint `373.065 MiB`，headroom `5,770.935 MiB`，MLX active `6` bytes，cache `0` bytes。
- **Verified**：15 步轨迹包含 47 个键，`latent_14` 与 decoder input bitwise 相同。输出包含 `paint.glb`、`albedo.rgb8`、`material.rgb8`、`coverage.u8`、`conditions.safetensors`、`diffusion-output.safetensors` 和 `trajectory.safetensors`。
- **Verified**：使用相同网格、UV、相机和独立 coverage 参考做结构校验，GLB 几何与 UV 顺序精确，内嵌 albedo / metallic-roughness 精确，coverage IoU `1.0`，GLB SHA-256 为 `cfdddac8268fc05cf8e4bda51c42b4b2122c4f6449a11c5baeb13b33d0cb18d5`。
- **Verified**：用历史 Python Quality capture `paint-denoise-pr.5PQOwbic/{robot,aloe}/capture` 对本轮真机输出执行独立 `paint_engine.py compare --require-trajectory`。结构导出仍通过，但严格条件/轨迹 parity 未通过。Robot 仅 9/27 条条件逐位相同，首个失败 `guided_3`，42/75 轨迹项超限，末步 latent NRMSE `0.023826`。Aloe 仅 9/27 条条件逐位相同，首个失败 `guided_10`，8/75 轨迹项超限，末步 latent NRMSE `0.008467`。原始 JSON 保存在各证据目录的 `python-quality-compare.json`。

## 验收口径

本轮已满足终态成功和完整输出回读门槛，计入 iPhone 16 Pro Max Paint 的 Robot 样本验收。完整原始证据保存在 `experiments/apple-mobile-runtime/evidence/paint-engine-usb-20261230-robot/`，包括 fixture、receipt、telemetry、output、哈希和结构校验 JSON。

## 归档

本轮证据已压缩为 117 MiB 的只读归档并拆成两个分卷上传到 [Hunyuan3D Apple Runtime Evidence 2026-12-30](https://drive.google.com/drive/folders/18ytulMmMjf1Dw6mlISss4wSZPd80uWrn)。

- `paint-engine-usb-20261230-robot-20261230.tar.gz.part-00`：Drive file `1B3AlV1B2yEwyYG7hDjLGWqBDL4KfJV-h`
- `paint-engine-usb-20261230-robot-20261230.tar.gz.part-01`：Drive file `1WN4cLlqo6XLLwKhejdILh8aHfKZZdOgr`
- 归档 SHA-256 与分卷 SHA-256 清单也已上传。上传成功后本地临时压缩文件会删除，研究目录中的原始证据保留。

## Aloe 双样本复验

### 运行身份

- 设备：iPhone 16 Pro Max（`iPhone17,2`）
- 系统：iOS `27.3.1`
- 连接：USB / CoreDevice
- App：`org.hunyuan3d.experiments.MemoryProbe.personal`
- 运行 UUID：`14311B3E-7DA2-47DD-9D8C-BCFE762AA3B0`
- 模式：`--probe-paint-engine`
- 样本：Aloe
- 模型资产目录：`Documents/paint-assets-BC960B81-1560-4824-A6A7-235C6CEC8087`

### 已验证现场

- **Verified**：终态 `receipt.json` 为 `{"status":"success","reason":"completed"}`。telemetry 共 21,864 行，端到端耗时 `1,050.778 s`。
- **Verified**：XNU `phys_footprint` 峰值 `2,651.267 MiB`，最低 `os_proc_available_memory` `3,492.170 MiB`。最高 MLX active `2,455,292,812` bytes，最高 MLX cache `173,359,108` bytes。最终释放后 footprint `429.877 MiB`，headroom `5,714.123 MiB`，MLX active `6` bytes，cache `0` bytes。
- **Verified**：15 步轨迹包含 47 个键，`latent_14` 与 decoder input bitwise 相同。输出包含 `paint.glb`、`albedo.rgb8`、`material.rgb8`、`coverage.u8`、`conditions.safetensors`、`diffusion-output.safetensors` 和 `trajectory.safetensors`。
- **Verified**：GLB 几何与 UV 顺序精确，内嵌 albedo / metallic-roughness 精确，coverage IoU `1.0`，GLB SHA-256 为 `c1b6030d92563493ab6f3efc561018ae2ccee771df773509591f58a89066ee30`。
- **Verified**：用历史 Python Quality capture `paint-denoise-pr.5PQOwbic/aloe/capture` 对本轮真机输出执行独立 `paint_engine.py compare --require-trajectory`。结构导出通过，但严格 parity 未通过，9/27 条条件逐位相同，首个失败 `guided_10`，8/75 轨迹项超限，末步 latent NRMSE `0.008467`、cosine `0.999964`。原始 JSON 保存在证据目录的 `python-quality-compare.json`。

### 双样本口径

| 样本 | 结果 | 耗时 | XNU 峰值 MiB | 最低余量 MiB | 释放后 MLX active / cache | GLB 结构 | coverage IoU |
|---|---|---:|---:|---:|---:|---|---:|
| Robot | `success/completed` | 1,075.483 s | 2,631.424 | 3,511.920 | 6 B / 0 B | 通过 | 1.0 |
| Aloe | `success/completed` | 1,050.778 s | 2,651.267 | 3,492.170 | 6 B / 0 B | 通过 | 1.0 |

两例均完成完整 15 步 Paint、VAE 解码、贴图烘焙与 PBR GLB 导出，且释放后 MLX cache 为零。两例支持 **Verified：iPhone 16 Pro Max 8 GB 在固定 fixture、预置模型资产和 Increased Memory Limit 签名条件下可完成独立 Paint 端到端流程**。这不等同于对任意照片输入、任意设备或 App Store 默认签名的普遍承诺。

### 严格 Python Quality 配对复核

本轮新增的比较不是“只看成品”的复核，而是把真机输出与同 fixture 的 Python Quality capture 逐项对齐。两例的几何、UV、内嵌贴图和 GLB 结构均通过，条件张量和 15 步轨迹则保留为未通过项。Aloe 的末步仍处于较低误差区间，Robot 的中后段误差明显累积。该结果把下一阶段重点收敛到 `model_input`、`paint_dino` 以及首个失败 guided 分支之前的算子差异。

### Aloe 归档

**Verified**：原始 Aloe 证据仍保留在仓库实验目录。只读归档 SHA-256 为 `0bd7f803ec1cc195be71b491b046de1f38a40a3f446dcbf9055f43bcd3b61d92`，因 Drive connector 单文件 100 MiB 限制拆为两个分卷上传至 [Hunyuan3D Apple Runtime Evidence 2026-12-30](https://drive.google.com/drive/folders/18ytulMmMjf1Dw6mlISss4wSZPd80uWrn)。

- `paint-engine-usb-20261230-aloe-20261230.tar.gz.part-00`：Drive file `1SBuNjrB6Hdu79FE3WE14UENfCYyzkCki`
- `paint-engine-usb-20261230-aloe-20261230.tar.gz.part-01`：Drive file `17DmqhEJukhAOH8ELK01-PHEcIWaRtVP-`
- 归档与分卷 SHA-256 清单已作为本地临时上传校验输入生成并核对，临时压缩包和分卷在本轮结束时删除。

