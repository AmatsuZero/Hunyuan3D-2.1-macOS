# Paint current-source 真机双样本回放（2027-01-01）

**Verified**：以 `32e02b655d73bf2da8a723e698b47d1cb1382dd3`（相对 `03f7ebab2dca206f54f67004057a623144fa204d` 的 scoped runtime diff 为空）构建的 current-source Paint 在 iPhone 16 Pro Max 完成 Aloe 与 Robot 两个新 UUID 回放。两次均返回 `success/completed`，各完成 45 个 CFG 分支与 12 张解码视图。完整回放与输出哈希、遥测、结构校验和 `validate-pair-member.sh` 回执均已保留。

| 样本 | 轨迹通过 | 首个失败 | 最大 NRMSE | 最低 cosine | final latent NRMSE | coverage IoU | atlas | XNU 峰值 MiB | MLX 峰值 MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Aloe | 66/75 | `guided_10` | 0.0246581501 | 0.9996959717 | 0.0104991832 | 0.9999980943 | 通过 | 2624.7520 | 2341.5497 |
| Robot | 38/75 | `guided_4` | 0.0646693287 | 0.9979096587 | 0.0215022682 | 0.9999995460 | 失败 | 2586.4238 | 2341.5497 |

**Verified**：两例都通过 ordered geometry、ordered UV、embedded pixels 和 coverage gate；Aloe 的 atlas 通过，Robot 的 albedo/material MAE 为 `1.126558` / `1.430193`，超过 `1.0`。两例都没有通过 #13 的严格双样本要求（每个 trajectory 指标 NRMSE ≤ `0.01` 且 cosine ≥ `0.9999`，final latent 同样受控）。Aloe 的 thermal state 从 nominal 到 serious；Robot 全程 serious；两例均无 memory warning，释放 cache bytes 为 0。

**Documented**：原始 `engine.json`、`device-vs-mac-trajectory.json`、`quality-v2.json`、`quality-v2-atlas.json`、`resources.json`、日志和 `SHA256SUMS` 位于 `experiments/apple-mobile-runtime/evidence/paint-current-source-device-replay-94418bc0-d8fa-4c85-ae64-a163060370dd/`。摘要数据见 [逐项 JSON](76-paint-current-source-paired-device-replay-20270101.json)。这两例使用独立 UUID，未覆盖历史证据。[研究 #67](67-paint-paired-device-acceptance-20270101.md) 的 Aloe、Robot 分别有 8 和 27 项轨迹超限，本轮为 9 和 37 项。

**Blocked**：结果证明 current-source 安装、完整去噪、结构导出和设备回读路径可重建，但没有通过 #13；不能把独立构建的漂移直接归因于 source regression，也不能关闭 #13 或 Milestone #8。继续比较相同 operands 的 Python / historical Swift / current Swift 算子边界，待冻结双样本门槛通过后再安排下一轮完整真机回放。
