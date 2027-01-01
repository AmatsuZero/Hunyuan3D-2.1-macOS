# Paint：在 iPhone 上替换首个空间投影（2027-01-01）

**Verified**：把首个 Transformer 收到的三路投影同时换成 Mac 的 FP16 结果后，iPhone 16 Pro Max 的 Robot 冻结第 4 步确实改变，但与 Mac 的差异没有缩小。单独对齐首个投影不足以对齐这一步。

Mac 和 iPhone 使用相同的 dense 权重、Python Quality 条件、Mac 的 `latent_3` 以及 `MLX_CONV_WINOGRAD=0`。替换只发生于 `down_0_0_0` 的 `proj_in` 与 Transformer 之间。两端的无替换对照都逐位复现研究 #89；替换时，三路原生投影仍与各自旧值逐位相同，三路实际消费的输入均与 Mac donor 逐位相同。Mac 用自己的 donor 重跑时，`noise_4` 和 `guided_4` 没有变化。

| 固定 Mac 为参照 | iPhone 原生 NRMSE | iPhone 用 Mac 投影 NRMSE |
| --- | ---: | ---: |
| unconditioned noise | 0.0004583558 | 0.0004588637 |
| reference noise | 0.0004982875 | 0.0004981233 |
| full noise | 0.0004948649 | 0.0005030546 |
| 三路 `noise_4` | 0.0004840123 | 0.0004869062 |
| `guided_4` | 0.0027187903 | 0.0027388575 |

**Verified**：iPhone 本机的 `guided_4` 在替换前后有 116,267 个元素的位模式不同，NRMSE 为 0.0026362041。相对于 Mac，替换后 `guided_4` 的 NRMSE 增加约 0.74%。因此首个投影差异会传播到去噪输出，但它不能单独解释剩余跨端误差，也不能由此推断任何一处下游算子是根因。

**Documented**：[比较、回执与哈希摘要](90-paint-first-projection-substitution-20270101.json)。本次在同一份 iOS 17.0 最低部署目标的签名 MemoryProbe 上执行。control UUID：`17CC108B-E013-4809-A691-7A0584167392`；donor UUID：`92DE1AFD-BD22-479A-B2A1-CE0DF80E3D23`。两轮均回读输入和输出，三路完成、无内存告警、释放后 MLX 缓存为零。单轮峰值 footprint 为 1723 / 1744 MiB，不作为生产内存结论。

**Verified**：macOS 与 iphoneos 的 `BlockParity` 和独立 Paint metallib 编译通过，iphoneos 的最低版本仍为 17.0。Mac CLI 验证拒绝缺少三路追踪、错误执行模式、重复 donor 以及键或形状不符的张量。

该探针仅能在显式指定 donor、冻结单步、逐路流式 CFG、零权重常驻且启用三路投影追踪时运行。Mac CLI 使用 `--substitute-first-spatial-proj-in=/absolute/PATH`；真机在冻结步夹具中设置 `substituteFirstSpatialProjIn: true`，并提供固定文件名 `first-spatial-proj-in.safetensors`。默认 Paint 策略未变。

**Hypothesis**：在两端使用同一投影时，首个 Transformer 内部或之后还有会被 CFG 放大的差异。下一步用同一 donor 对齐进入首个 Transformer 的张量，比较首个空间块中的中间量，找出剩余差异首次出现的位置。

**Blocked**：此结果未覆盖 Robot/Aloe 连续轨迹与 PBR 成品，#13 未通过验收；#15 和 #16 仍待对应实体设备。
