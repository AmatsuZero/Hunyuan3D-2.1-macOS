# Paint mobile same-process series — 2027-01-01

## 结论

- **Verified**：current-source signed Paint 在 iPhone 16 Pro Max 完成了一个同进程三轮 series。三轮使用新 UUID，series ID `D52B6339-BE92-4DCF-AA65-32F5891000F0`，同一 PID `7018`，顺序为 round 1 → round 2 → round 3。
- **Verified**：项目自带 `summarize_paint_series.py` 通过，三轮均 `success`，每轮 45/45 branch events，终态顺序为 `paint_success → released`，没有 `not_run`。
- **Verified**：三轮耗时分别为 `1097.357 s`、`1182.575 s`、`1203.851 s`；XNU 峰值分别为 `2592.346`、`2610.830`、`2535.268 MiB`；最低可用内存分别为 `3551.654`、`3533.170`、`3608.732 MiB`。
- **Verified**：三轮释放后的 `mlxCacheBytes=0`；没有 Memory Warning。第一轮经历 `nominal → fair → serious`，第二、三轮从 `serious` 开始并完成。
- **Verified**：`paint.glb`、albedo、material、coverage 在三轮保持相同哈希；trajectory、conditions 和 diffusion output 仍保留逐轮哈希，未被覆盖。
- **Documented**：该结果完成 #31 的单设备同进程持续行为子项，但不能证明 iPhone 17 Pro Max / iPad 的多设备边界，也不能单独关闭 #31 的完整自适应策略门禁。

## 证据与复现

紧凑汇总和输出哈希：

`experiments/apple-mobile-runtime/evidence/paint-series-device-E7CA344C-4324-4E8E-8813-94BC94FAC0CD/series-summary.json`

完整 UUID 目录仍保留在同一证据目录，包含每轮 receipt、telemetry、七个输出文件、设备目录回读、复制日志和 SHA-256。没有覆盖旧真机证据，也没有清理设备历史目录。

验证命令：

```sh
python3 -B experiments/apple-mobile-runtime/memory-probe/summarize_paint_series.py \
  experiments/apple-mobile-runtime/evidence/paint-series-device-E7CA344C-4324-4E8E-8813-94BC94FAC0CD/paint-engine-FFDE2DAE-4178-4731-AD6F-ECF15DEA7ECC \
  experiments/apple-mobile-runtime/evidence/paint-series-device-E7CA344C-4324-4E8E-8813-94BC94FAC0CD/paint-engine-6D1123C1-98A5-47DF-8AD0-1385F830A1E7 \
  experiments/apple-mobile-runtime/evidence/paint-series-device-E7CA344C-4324-4E8E-8813-94BC94FAC0CD/paint-engine-644C994A-B55F-4B7D-AD63-B350F68EC438
```

## 边界

- **Blocked**：当前只有 iPhone 16 Pro Max；设备列表中的 iPhone 17 Pro Max 为 `unavailable`，没有实体 iPad。
- **Documented**：三轮全程处于 serious 热状态的后两轮仍完成，但这不是持续多小时吞吐或跨设备自适应策略的发布门禁。
- **Hypothesis**：第二、三轮耗时增加与热状态、系统调度和 GPU 频率变化有关；本实验没有功耗或 GPU clock 采样，不能做因果归因。
