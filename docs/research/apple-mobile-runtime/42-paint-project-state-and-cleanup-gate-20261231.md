# Paint Engine Project State and Cleanup Gate — 2026-12-31

## 状态结论

- **Verified**：GitHub API 已恢复，当前主干为 `893cbdc6277901b7688080b6d6c4541013dbadb8`；PR #74 已合入。
- **Verified**：Project #1 中 #8 `验证 VAE Decoder 逐视角解码` 为 `Done`。
- **Verified**：Project #1 中 #13 `验收 iPhone 16 Pro Max 的双样本完整 Paint` 为 `Validation`；current-source iPhone 16 Pro Max 回放成功，但 dense 精度门禁仍未通过，因此不能标记 Done。
- **Verified**：Project #1 中 #15、#16 仍为 `Blocked`，分别缺少 iPhone 17 Pro Max 和实体 iPad 验收条件。
- **Verified**：Milestone #8 API 回读为 `open_issues=3`、`closed_issues=23`，所以 Milestone 不能显示为完成。
- **Verified**：current dense checkpoint audit 的首个严格 condition 失败为 `up_3_2_0`，首个严格 trajectory 失败为 `guided_11`；最大 trajectory NRMSE `0.0213060637`，最低 cosine `0.9997730097`。
- **Verified**：current-source iPhone 16 Pro Max run `C9BA57BD-9D3B-48BA-9E02-AC0FC892D324` 成功完成结构、PBR 嵌入和覆盖检查；原始证据保存在 `experiments/apple-mobile-runtime/evidence/paint-engine-current-source-device-BAF55054-DF09-4CD0-A40B-45147369AB98/`。
- **Hypothesis**：历史 dense baseline 的 source/build/kernel 根因仍未在 `up_3_2_0` 内部拆到具体算子。
- **Verified**：q8 bundle 格式审计通过，但 q8 严格跨主机 parity 失败，继续保持 opt-in，不进入默认 Quality 策略。

## 清理门禁

- **Blocked**：`/private/tmp/hy3d-paint-dense-device.taqugz` 约 9.7 GiB，包含当前 dense 回放所需模型权重和两套 fixture；当前证据目录没有完整权重副本，因此本阶段不删除。
- **Documented**：`/private/tmp/hy3d-rasterizer-package.FiHTBk` 约 1.3 GiB，包含 DerivedData、个人签名 App 和 dSYM；可重建日志与安装回执已归档到 `experiments/apple-mobile-runtime/evidence/paint-rasterizer-package-20261231/`，但删除前仍需确认没有活动进程、设备回放或后续复用。
- **Documented**：未使用无范围 `git clean`；未修改 `./artifacts` 权重；未删除任何 worktree 或仍被分支引用的目录。

## 下一阶段

1. 在 `up_3_2_0` 内继续增加有限观测点，保存新的 UUID 证据目录，定位 block 内的首个算子差异。
2. 维持 #13 `Validation`、#15/#16 `Blocked`，直到各自验收门禁有新证据。
3. 仅在临时目录已完整归档或上传并完成哈希回读后，删除对应临时目录并保存删除日志。
