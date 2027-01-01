# Paint：拆分首个 self-attention 的 Q/K/V 与注意力输出（2027-01-01）

**Verified**：Robot 冻结第 4 步继续使用同一份 Mac FP16 `proj_in` donor。Mac 与 iPhone 16 Pro Max 的 albedo 和 material 两路自注意力输入均逐位一致；两个平台各自的 28 个已有张量也逐位复现 [#127 回放](91-paint-first-transformer-boundaries-20270101.md)。在两路中，Q、K、V 已出现约 0.000013–0.000014 的跨端 NRMSE，注意力输出处则达到约 0.00049，早于该注意力的输出线性投影。

| 路径 | Q NRMSE | K NRMSE | V NRMSE | 注意力 NRMSE | 输出投影 NRMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| albedo | 0.00001317 | 0.00001420 | 0.00001342 | 0.00049238 | 0.00058595 |
| material | 0.00001338 | 0.00001338 | 0.00001298 | 0.00048989 | 0.00051545 |

**Verified**：在 6 个视角、5 个 head 上各选 32 个 query 行，使用所有 4096 个 key 和相同 FP64 scaled-dot-product 公式，分别重算两端捕获的 Q/K/V。仅改变 Q/K/V 的重算结果之间 NRMSE 为 0.00000309（albedo）和 0.00000374（material）；原生注意力在同样的 query 样本上分别为 0.00048859 和 0.00049113。这是采样算术对照，尚未验证 GPU 消费相同 Q/K/V 时是否仍出现差异。

**Documented**：[边界、采样对照、运行 UUID 和校验哈希](92-paint-self-attention-qkv-boundary-20270101.json)。iPhone 运行 `45FA066A-6EB3-4C2A-8B7F-B3492427259E` 完成三路回放，输入回读和输出哈希通过，无内存告警，释放后 MLX 缓存归零。macOS 与 iphoneos BlockParity、独立 Paint metallib 及签名 iOS 17.0 MemoryProbe 的构建通过。

**Hypothesis**：在此次样本上，Q/K/V 的投影差异不足以解释注意力输出的差异。下一步让两端 GPU 消费同一份 FP16 Q/K/V，直接检查注意力输出和整步 `guided_4`；随后再验证任何修正能否同时改善 Robot 和 Aloe。

**Blocked**：#13 仍未完成双样本连续轨迹和 PBR 成品验收；#15/#16 仍待对应设备。默认 Quality 与 q8 opt-in 策略不变。
