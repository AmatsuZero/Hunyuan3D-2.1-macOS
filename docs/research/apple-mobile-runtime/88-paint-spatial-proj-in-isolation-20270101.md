# Paint：首个 spatial `proj_in` 隔离重放（2027-01-01）

**Verified**：研究 #87 在 Robot 固定第 4 步定位到 `down_0_0_0.proj_in`。本轮从同一次 Mac trace 提取 branch 0 的 `norm`、`proj_in.weight` 和 bias，单独构建 macOS BlockParity 与 iphoneos MemoryProbe 操作，使用同一份 FP16 操作数运行。

| 对照 | 结果 |
| --- | --- |
| 完整 Mac UNet vs 独立 fused FP16 | 逐位一致 |
| 完整 iPhone UNet vs 独立 fused FP16 | 逐位一致 |
| 独立 Mac vs 独立 iPhone | 22,565 个元素不同，NRMSE `0.0000125199`，cosine `0.9999999999` |
| Mac vs FP64 直接累加后 FP16 | NRMSE `0.0000088377` |
| iPhone vs FP64 直接累加后 FP16 | NRMSE `0.0000118635` |
| 分开 `matmul` 再加 bias vs 完整图 | NRMSE 约 `0.0003407` |

**Verified**：独立操作复现了完整图的差异；不加 bias 的 FP16 乘积也有 22,461 个元素不同。仅把融合投影的操作数升为 FP32，再将输出转回 FP16，两端各自仍逐位复现完整图。分开加 bias 增大了相对 FP64 参考的误差。由此可将差异复现到矩阵乘法，但还未定位到特定 Metal kernel、累加顺序或分块参数。

**Verified**：macOS BlockParity 与 iphoneos MemoryProbe 均编译成功。iPhone 16 Pro Max 真机回放 UUID 为 `F87A9008-B4B1-40EF-AC34-5FF4672C2EB0`；输入回读、输出 SHA-256、操作成功回执、无内存告警及释放后 `mlxCacheBytes=0` 均通过。macOS 上验证了非法形状不生成输出、已有输出不会被覆盖。

**Documented**：[逐项 JSON、哈希与回执](88-paint-spatial-proj-in-isolation-20270101.json)。原始操作数、Mac/iPhone 输出、日志和真机 UUID 保留在独立证据目录。

**Blocked**：本轮没有修改默认 Paint 数值策略，也没有证明连续 15 步轨迹会改善。#13 继续 In Progress；下一步应在保持同一操作数的条件下比较 MLX dense matmul 的 tile/精度选项，或取得同一平台的 Metal kernel 级证据。
