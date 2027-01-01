# Paint：在相同 FP16 输入上复现自注意力输出投影的跨端位差（2027-01-02）

**Verified**：从 [#130 的 Robot 冻结第 4 步](94-paint-sdpa-dispatch-20270101.md) 提取分支 2 的首个 albedo、material 自注意力输出。Mac regular Steel 与 iPhone 两路输入逐位相同。使用同一个 dense 权重文件中的 FP16 投影权重与偏置，经 USB 上传约 30 MiB 夹具，并回读核对 SHA-256。

| 输出 | Mac 独立回放对本机原图 | iPhone 独立回放对本机原图 | 两端独立回放的位差 / 元素数 | 跨端 NRMSE |
| --- | --- | --- | ---: | ---: |
| Albedo | 逐位相同 | 逐位相同 | 16,678 / 7,864,320 | 0.0000132699 |
| Material | 逐位相同 | 逐位相同 | 11,028 / 7,864,320 | 0.0000119113 |

**Verified**：生产形式 `addMM(bias, x, weight.T)` 在共同输入上复现了原图的跨端位差。复现不需要运行 SDPA 或重建其 live 张量。FP32 fused 再转 FP16 在各自设备上与 FP16 fused 逐位相同，不能消除差异；拆开乘法与偏置会改变本机逾 230 万个元素，跨端 NRMSE 也没有下降。

**Verified**：macOS/iphoneos 的 BlockParity 与 Paint metallib 均构建成功，签名 iOS 17.0 MemoryProbe 在 iPhone 16 Pro Max 上通过回放（UUID `C346B2A7-FAC5-4760-8583-828A1D1A208D`）。错误张量集在写出前拒绝，已存在的输出保持原 SHA-256。

**Documented**：[双端度量与输入、构建及回读哈希](95-paint-self-attention-output-projection-20270102.json) · [夹具与复核脚本](../../../experiments/apple-mobile-runtime/paint-self-attention-output/README.md)。原始证据在本地 UUID 阶段目录中。生产 Quality、q8 选项与最低系统版本未改。

**Hypothesis**：残差与设备端 GEMM 内核或其累加顺序有关；本次没有捕获其实际 dispatch。Reference 与 Multiview 的增量差异比这处投影大一个数量级，且未随 #130 的开关变化，下一步优先隔离两者并量化对整步的贡献。

**Blocked**：#13 仍需同一候选完成 Robot/Aloe 连续轨迹及 PBR 成品验收；#15/#16 仍需对应真机。
