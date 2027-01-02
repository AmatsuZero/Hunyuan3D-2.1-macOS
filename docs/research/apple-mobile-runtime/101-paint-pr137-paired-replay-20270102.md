# Paint：PR #137 打包修复后的双样本真机复验（2027-01-02）

**Verified**：基于源码 `ff77ee1813a2ca2755b2be016e322e78a21a7f4e` 并通过 [PR #137](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/pull/137)（merge SHA `0d7663f5af2b80049a52b9f9ab3a1321f383fb6c`）的 `prepare_paint_app.sh` 独立编译注入 iPhoneOS Paint AOT `default.metallib` 后，同一签名 iOS 17.0 `MemoryProbe` 候选在 iPhone 16 Pro Max 上串行完成了 Aloe 与 Robot 两个完整 Paint 回放。此前因复用了 MLX `default.metallib` 触发的 `missingRasterizer` 失败目录予以保留。

**Verified**：两例均返回 `success/completed`、`verify.exit=0`（仅表示核验报告生成完成，不代表通过验收），完成 15 步、45/45 个顺序 CFG 分支与 12 张解码视图，无内存告警，释放后 MLX cache 为 `0`；两套 `result.sha256` 与 `validation/SHA256SUMS` 均回读通过。

| 样本 | 运行 UUID | 耗时 s | XNU 峰值 MiB | MLX 峰值 MiB | 热状态 | Python 轨迹 / 历史 Mac 轨迹 | 首个超限 | 最大 NRMSE | 最低 cosine | `latent_14` NRMSE | coverage IoU | 图集 |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Aloe | `B72C08E3-FC82-45A3-AEBB-50E56F9F16FA` | 1038.86 | 2602.06 | 2341.55 | `nominal -> serious` | 66/75 | `guided_10` | 0.0246581501 | 0.9996959717 | 0.0104991832 | 0.9999980943 | 通过 |
| Robot | `5660A592-EFE1-4D15-BC4C-8F36E1B38D24` | 1155.39 | 2529.91 | 2341.55 | `serious -> serious` | 38/75 | `guided_4` | 0.0646693287 | 0.9979096587 | 0.0215022682 | 0.9999995460 | 失败 |

**Verified**：两例的几何顺序、UV 顺序与内嵌像素均通过，并与[研究 #80](80-paint-precise-iphone-pair-20270101.md)（及研究 #76）的真机输出逐张量逐字节一致：`conditions.safetensors` `27/27`、`trajectory.safetensors` `47/47`、`diffusion-output.safetensors` `2/2`，以及 `albedo.rgb8`、`material.rgb8`、`coverage.u8`、`paint.glb` 四个导出文件全部相同。Robot 图集 `albedo` / `material` MAE 分别为 `1.1265583` / `1.4301929`（p95 `4.0` / `6.0`），`quality-v2.json` 与 `quality-v2-atlas.json` 均为 `passed: false`。

**Verified**：接手时原主机 watcher 已在 `poll-88.log` 后退出，但设备端 Robot PID 8320 仍在写入遥测；接续只读观察至完成（19 次轮询）后取回全部产物并完成 CPU 核验，未重启应用、未复用 UUID、未覆盖原始轮询日志。

**Documented**：候选产物 SHA-256 为二进制 `f0ea632fa321de190a8cd7f0efc2380216346ab2b56630648e129fc5373ffaa7`、Paint metallib `4d8ae8c5046e27d248e4a706fbc4021a42cd317a682d9ddbd224553aa175b4fe`、MLX metallib `34acf28976468aab11688f672c22001e94331645a5b84060ee68e1ff1ce497ba`。[指标与哈希 JSON](101-paint-pr137-paired-replay-20270102.json) 不含设备标识、签名资料或 provisioning profile。原始回放与验证产物保存在本地证据目录 `experiments/apple-mobile-runtime/evidence/paint-issue13-current-source-D5448834-6B14-4EEA-86C7-F315C2138D07/`；旧 `missingRasterizer` 失败目录 `paint-issue13-current-source-7962B619-0B8B-439B-B6F6-5F7D01CB5CF9/` 保留。

**Blocked**：PR #137 修复的是打包与资源查找，不是数值漂移；Aloe 与 Robot 均未通过严格轨迹门槛（NRMSE ≤ `0.01`、cosine ≥ `0.9999`）且 Robot 图集未通过，因此 [Issue #13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 与 Milestone #8 保持打开。下一步在 Robot 冻结第 4 步同时检查跨端 NAX/Steel 调度组合及高精参考，先证明候选改善整步，再用新 UUID 做双样本完整验收。q8 保持 opt-in，默认 macOS Python/MLX 入口和 iOS 17.0 最低版本不变。
