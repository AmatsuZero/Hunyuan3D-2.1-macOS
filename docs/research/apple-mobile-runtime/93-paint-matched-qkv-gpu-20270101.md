# Paint：两端 GPU 使用相同 Q/K/V 的因果对照（2027-01-01）

**Verified**：固定 Robot 冻结第 4 步的输入、Mac `proj_in` 和完整条件 CFG 分支，在 Mac 与 iPhone 16 Pro Max 的首个 Transformer 自注意力中，替换 albedo、material 两路的 Q/K/V。六个实际消费的 FP16 张量都与同一份 Mac donor 逐位一致，注意力输出的跨端差异仍约为 0.00049 NRMSE。此次输入的 Q/K/V 漂移不足以解释注意力输出的差异。

| Mac 对 iPhone · NRMSE | 保留原生 Q/K/V | 匹配 Q/K/V |
| --- | ---: | ---: |
| Albedo 注意力输出 | 0.0004923843 | 0.0004923838 |
| Material 注意力输出 | 0.0004898918 | 0.0004899004 |
| Albedo 注意力输出线性投影 | 0.0005859541 | 0.0005859081 |
| Material 注意力输出线性投影 | 0.0005154468 | 0.0005154517 |
| 首个 Transformer 的 `proj_out` | 0.0008770600 | 0.0008769095 |
| 分支 2 的噪声预测 | 0.0005030546 | 0.0004975778 |
| 整步 `guided_4` | 0.0027388575 | 0.0027277100 |

**Verified**：未替换的对照在各平台逐位复现[研究 #92](92-paint-self-attention-qkv-boundary-20270101.md)的 40 个张量。替换时两端的原生 Q/K/V 和分支 0、1 噪声预测仍各自逐位一致；Mac 使用自己的 donor 后，所有 40 个已有张量都不变。iPhone 的整步输出因替换而改变（同机 NRMSE 0.002100675），但相对固定 Mac 参考的整步误差仅下降约 0.41%。两次真机回放均完成三路、无内存告警，释放后 MLX 缓存归零。

**Documented**：[完整指标、设备 UUID 和输出 SHA-256](93-paint-matched-qkv-gpu-20270101.json)。诊断仅在冻结步、逐分支流式回放中显式启用。macOS/iphoneos 的 BlockParity 和独立 Paint metallib 门禁通过；签名的 iOS 17.0 MemoryProbe 已安装并运行。保留原始张量、遥测、夹具回读与构建产物。

**Hypothesis**：在本次固定输入上，注意力计算路径是首个仍存在显著跨端差异的边界；尚未区分 Metal 内核选择、中间精度或运算顺序。下一步先用同一输入比较可控精度的注意力候选，再检查 Robot 与 Aloe 的连续去噪轨迹和 PBR。

**Blocked**：Issue #13 仍待双样本连续轨迹与 PBR 成品验收。默认 Quality 和 q8 opt-in 不变。
