# Current-source Paint device replay follow-up (2027-01-01)

## 结论

- **Verified**：从当前 checkout `4d5b3d0623338cfd5f7a4e65e64e1d990aa7af69` 构建、签名并安装的 `MemoryProbeIncreased.personal.app` 在 iPhone 16 Pro Max（UDID `00008140-0008703436D3001C`，iOS `27.3.1`）完成完整 `paint-engine` 回放，回执为 `status=success` / `reason=completed`。
- **Verified**：结构验收通过：ordered geometry、ordered UV、embedded albedo、embedded metallic/roughness 均 exact，coverage IoU `1.0`。输出包含 `paint.glb`、12 张视图对应的图集、coverage、conditions、diffusion output 和 15-step trajectory。
- **Verified**：运行约 `1073.41 s`；采样物理驻留峰值 `2614.39 MiB`，最低 `osProcAvailableMiB` `3528.98 MiB`；终态释放后 `mlxCacheBytes=0`，无 memory warning。
- **Blocked**：与 macOS current dense Swift 轨迹的严格 parity 仍失败，首个失败为 `guided_4`，trajectory 最大 NRMSE `0.0646693`，最低 cosine `0.9979097`，最终 latent NRMSE `0.0215023`、cosine `0.9997688`。#13 继续保持 In Progress，不能标记为完整双样本 Quality 通过。

## 证据

新的 UUID 证据目录：

`experiments/apple-mobile-runtime/evidence/current-source-device-replay-238302BE-A2CE-4BA7-9CD1-840ACD6C4F40/`

- `git-sha.txt`：`4d5b3d0623338cfd5f7a4e65e64e1d990aa7af69`
- `recovered-receipt.json`：成功回执
- `recovered-telemetry.jsonl`：22,317 行原始遥测
- `recovered-output/`：设备原始输出
- `structure-verify.json`：结构与覆盖结果
- `current-dense-vs-mac-dense.json`：跨主机条件、75 项 trajectory 和最终 latent 比较
- `recovered-SHA256SUMS.txt`：回收文件哈希

本次使用已存在的只读设备 Paint 资产与新 fixture 目录，没有修改 `artifacts/` 权重；`.venv` 保留复用。

## 影响

- **Verified**：签名、CoreDevice、资源注入和完整设备执行链已经恢复并可重建。
- **Hypothesis**：`model_input` 与 `paint_dino` 仍在合理门限内，严格 drift 继续从 Inner UNet `guided_4` 扩大；这支持继续沿 `first Inner UNet guided branch` 前移 checkpoint 的诊断顺序，但尚未证明唯一根因。
- **Blocked**：PR #94 的 required `build-kit` 仍因 Runner #17 checkout/mirror 的 `not our ref` 在编译前失败；本地双端 MetalToolchain 门禁已通过，不能替代远端 required check。
