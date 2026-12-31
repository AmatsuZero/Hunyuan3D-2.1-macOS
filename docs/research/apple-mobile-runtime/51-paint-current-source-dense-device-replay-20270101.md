# Paint Current-Source Dense Device Replay — 2027-01-01

## 结论

- **Verified**：当前源码 `9f3dba1` 的 dense FP16 Paint 在 iPhone 16 Pro Max 完成了 15 步生成、解码、PBR GLB 导出和结束释放。新的真机运行 UUID 是 `B1C71E31-D075-4327-B4DC-B66EE9EEE5A3`。
- **Verified**：回执为 `status=success`、`reason=completed`；结构检查通过，ordered geometry、ordered UV、embedded albedo、embedded metallic/roughness 均 exact，coverage IoU 为 `0.9999990920411506`。
- **Verified**：本轮使用 dense FP16 DINO、Reference UNet 和 Inner UNet。遥测 23,130 行，`phys_footprint` 峰值 `2658.8143920898438 MiB`，最低 `osProcAvailableMiB` `3485.1856079101562 MiB`；结束后 `mlxCacheBytes=0`，`mlxActiveBytes=6`。
- **Verified**：初始 latent channels 与 macOS current dense reference bitwise identical，sigma 最大绝对差为 `0.0`。
- **Blocked**：iPhone 与 macOS current dense 的严格轨迹 parity 未通过。75 项轨迹中 27 项超限；首个超限为 `guided_4`，最大 trajectory NRMSE `0.04671419901699822`、最低 cosine `0.9989088028613182`，final latent NRMSE `0.01763959244737012`、cosine `0.9998444603191197`。
- **Hypothesis**：本轮同时观察到 `up_2_0_0`、`up_2_1_0`、`up_2_2_0` 与 `up_3_2_0` condition 超限，但这只能说明差异已经传播到这些 checkpoint，不能单独证明某个 Metal kernel 或 Transformer 分支是根因。历史 baseline drift 仍需与对应的历史 Swift checkpoint 逐项对齐。

## 运行与证据

真机是 iPhone 16 Pro Max，UDID `00008140-0008703436D3001C`。设备回放目录为：

```text
experiments/apple-mobile-runtime/evidence/
paint-engine-current-source-dense-65017C4F-FCC2-4DD6-99E9-9429CBC180E5/
retry-17B7901D-E527-49CB-BA94-1EAD53609B76/
```

设备端运行目录为 `Documents/paint-engine-B1C71E31-D075-4327-B4DC-B66EE9EEE5A3`。本轮权重是只读复制，来源为 `artifacts/mlx-bundles/paint` 和 `artifacts/dinov2-giant`；没有修改 `./artifacts`。原始 `receipt.json`、`telemetry.jsonl`、输出文件、结构校验和跨主机比较 JSON 均保留在上述目录。

导出的 GLB SHA-256 为：

```text
269330d64582cba67e6d4d1b2b7ae231ce4fbc0d5bf674975f03cef17a66b1c2
```

摘要哈希文件为 `retry-17B7901D-E527-49CB-BA94-1EAD53609B76/summary-sha256.txt`。其中 `summary.json`、`structure-verify.json` 和 `current-dense-vs-mac-dense.json` 是本阶段的主要可重建入口。

## 数值边界

`model_input` NRMSE 为 `0.0012713121559910802`、cosine `0.9999991918837278`；`paint_dino` NRMSE 为 `0.0010563371923725316`、cosine `0.9999994420760671`。这些输入级结果通过当前比较器门槛，但不能推导出完整去噪轨迹通过。

Condition 级别的首批失败包括：

| checkpoint | NRMSE | cosine |
|---|---:|---:|
| `up_2_0_0` | 0.0186918901 | 0.9998253444 |
| `up_2_1_0` | 0.0122396551 | 0.9999251379 |
| `up_2_2_0` | 0.0103773738 | 0.9999461902 |
| `up_3_2_0` | 0.0108891837 | 0.9999407439 |

这与历史 macOS baseline 在 `up_3_2_0` / `guided_11` 的独立 drift 记录相关，但不把两种比较混为同一个根因。当前设备与 macOS 的 build provenance、Metal 数学路径和历史 Swift tensors 仍需共同核对。

## 项目状态影响

- **Verified**：这次回放证明 current-source Paint 在 iPhone 16 Pro Max 可完成端到端执行、导出和结构验收。
- **Blocked**：它不能关闭 Issue #13，因为 #13 的验收口径仍包含 dense 严格数值 parity 和双样本完整 Paint。
- **Documented**：q8 继续保持 opt-in；本阶段没有修改默认 Quality 策略，也没有修改 macOS 默认 Python/MLX 入口。
- **Documented**：下一步应继续 checkpoint 级定位或补齐历史 Swift 对照输入；不要以本次结构成功回放替代精度门禁。

## 可重建命令入口

本阶段使用的比较结果可以从以下文件重新读取：

```bash
.venv/bin/python - <<'PY'
import json
p = "experiments/apple-mobile-runtime/evidence/paint-engine-current-source-dense-65017C4F-FCC2-4DD6-99E9-9429CBC180E5/retry-17B7901D-E527-49CB-BA94-1EAD53609B76/summary.json"
d = json.load(open(p))
print(d["receipt"])
print(d["structure"])
print(d["cross_host"]["final_latent"])
PY
```

`.venv` 是长期复用环境，不随本轮实验删除或重建。
