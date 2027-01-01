# Paint：固定 Q/K/V 后对齐 Metal SDPA 内核（2027-01-01）

**Verified**：在 `7b8e420` 的 Robot 冻结第 4 步，Mac 和 iPhone 16 Pro Max 的默认构建使用了不同的自注意力内核。Mac 用 NAX（query tile 64），iPhone 用普通 Steel（query tile 32）。Mac 诊断切换到普通 Steel 后，分支 2 的首个 albedo、material 自注意力输出均与 iPhone 逐位相同。三次运行中两路的六个 FP16 Q/K/V 操作数均与同一 donor 逐位相同，各有 30 条匹配形状的 dispatch 记录。

| Mac 对 iPhone · NRMSE | Mac 默认 NAX | Mac 诊断 regular |
| --- | ---: | ---: |
| 首个 albedo 自注意力输出 | 0.0004923838 | 0 |
| 首个 material 自注意力输出 | 0.0004899004 | 0 |
| albedo 输出线性投影 | 0.0005859081 | 0.0000132699 |
| material 输出线性投影 | 0.0005154517 | 0.0000119113 |
| Reference attention 增量 | 0.0004519221 | 0.0004519221 |
| Multiview attention 增量 | 0.0005010182 | 0.0005010182 |
| 首个 Transformer `proj_out` | 0.0008769095 | 0.0006981408 |
| `guided_4` | 0.0027277100 | 0.0027185352 |

**Verified**：对齐内核足以消除两个被测自注意力输出的位差，之后的输出线性投影仍有位差。整步 NRMSE 仅下降约 0.34%。诊断切换作用于所有匹配形状的 SDPA，不能把整步变化归因于单一层。两端默认路径各自逐位复现研究 #93 的全部 46 个张量；新 iPhone 回放完成三路，无内存告警，释放后缓存为零。

**Documented**：[逐项数值、真机 UUID、编译产物和 SHA-256](94-paint-sdpa-dispatch-20270101.json) · [诊断补丁与复核程序](../../../experiments/apple-mobile-runtime/paint-sdpa-dispatch/README.md)。macOS/iphoneos 的 BlockParity 和独立 Paint metallib 门禁均通过，签名 iOS 17.0 MemoryProbe 已安装并回放。生产 Quality、q8 opt-in 与最低系统版本未改。

**Hypothesis**：固定普通 Steel 输出后，剩余差异应先检查输出线性投影，以及没有随本次开关变化的 Reference / Multiview 算子；本次没有隔离这些算子的输入和内核。

**Blocked**：#13 仍需 Robot/Aloe 连续轨迹与 PBR 成品验收；#15/#16 仍待对应实体设备。
