# Paint：对齐 MLX LayerNorm 的 Metal 编译精度（2027-01-01）

**Verified**：冻结第 14 步的偏差可归因于 AOT 资源构建中 MLX `layer_norm.metal` 的编译参数。相同的 Swift 软件、输入、权重、设备和 SDK 下，只对该 Metal 编译单元添加 `-fno-fast-math`，Aloe 和 Robot 的首个 ResNet `norm1` 从 527／501 个 FP16 元素不同变为全部逐位相同。默认库上的隔离算子复现了[研究 #78](78-paint-first-resnet-trace-20270101.md)的整网边界差异；精确库的相同隔离算子复现 Python MLX 0.32.4。

| 门槛 | Aloe：对照 → 精确库 | Robot：对照 → 精确库 |
| --- | ---: | ---: |
| 冻结 step14 `guided_14` NRMSE | 0.014619224 → 0 | 0.015918114 → 0 |
| 冻结 step14 `guided_14` cosine | 0.9998931428 → 1 | 0.9998733094 → 1 |
| Mac 15 步闭环指标（精确库） | 75/75，最大 NRMSE 0 | 75/75，最大 NRMSE 0 |
| Mac 闭环共有张量（精确库） | 47/47 逐位一致 | 47/47 逐位一致 |

**Verified**：隔离阶段使用同一份 BlockParity 可执行文件，交换默认库和仅改 LayerNorm 编译参数的库。两例的冻结 `noise_14` 和 `guided_14` 都逐位匹配 Python。用交付构建脚本重编后，Mac 实际装载的库与 A/B 精确库 SHA-256 一致。15 步闭环各自消费上一步自己的 latent，固定初始张量和条件；不仅通过 NRMSE ≤ 0.01、cosine ≥ 0.9999，而且共有张量原始字节相同。macOS 与 iphoneos 的资源模式 BlockParity／metallib 均编译通过，iphoneos 构建仍为 iOS 17.0。

**Documented**：`build_paint_metallib.sh` 现将上述编译参数用于由 `MLX_METAL_ROOT` 提供的 `layer_norm.metal`（MLX Swift 生成的扁平目录）；其他编译单元维持原参数。iOS 使用外置资源构建时，把对应库嵌入 MLX 的 Cmlx 资源 bundle；Paint 自己的 AOT bundle 仍需包含 Paint kernel。改变编译参数不改变权重、运行时计算 dtype、macOS 默认 Python/MLX 入口或 q8 opt-in。单独的 FP32 仿射并不复现参考，不能替代该修复。

**Documented**：[逐项 JSON](79-paint-layernorm-metal-precision-20270101.json)。两份隔离对照的原始张量、完整闭环输出、编译日志、SHA-256、命令和守卫回执均保存在本机 `experiments/apple-mobile-runtime/evidence/paint-groupnorm-isolation-20270101-f9d226c9-a9c0-423d-9424-c826e1ed6259/`。资料不包含设备凭据或签名资料。

**Blocked**：该 PR 的通过范围是 Mac 固定条件去噪和两平台编译；仍需同一当前源码候选在 iPhone 16 Pro Max 跑 Aloe／Robot 完整 Paint，验证轨迹、final latent、图集和结构后才能关闭 #13。这个结果没有证明历史 step11 的任意构建都使用同样的 Metal 参数。

**Documented**：后续[研究 #80](80-paint-precise-iphone-pair-20270101.md)已完成 iPhone 双样本回放；完整导出通过，严格轨迹和末步门槛仍未通过。
