# macOS Paint Quality 策略收口（2026-12-31）

## 结论

状态为 **PartiallyVerified**。

本地分支已加入一个可选的 `quality` 执行策略。默认策略行为保持原样，macOS 端不因移动端约束被强制降级。

`quality` 策略启用以下跨平台可复用优化：

- Reference UNet 使用 `reference_only` lean 结构，严格加载与 bundle 的 686 个参数对齐，且 reference Transformer GroupNorm 显式使用 `1e-6`。
- Paint VAE encode 使用 chunk=1，并在每个 chunk 后执行 `mx.eval()`。
- Paint VAE decode 使用 chunk=1。
- launcher 接受 `--execution-policy quality`，默认仍为 `default`。

对应提交为 `91a3bd1 feat: add opt-in macOS Paint quality policy`。

## 已验证

- `python -m py_compile` 通过，覆盖本次修改的 7 个 Python 文件。
- `tests.test_launchers` 通过，26/26。
- Paint fixture 单元测试通过，6/6。
- VAE chunk 顺序测试覆盖逐 chunk `encode` 与 `mx.eval()` 调用顺序。
- Reference norm 测试覆盖完整与 lean Reference UNet 的 `1e-6` 配置。
- 新增参数均有向后兼容默认值。`default` 继续使用原有 decode chunk=2、未分块 encode 和完整 Reference UNet。
- `git diff --check` 通过。

## 未验证与阻塞

- 当前沙箱没有可用 Metal device，因此 `tests.test_mlx_paint_vae` 无法执行 MLX runtime。
- MetalToolchain 缺失，完整 Swift/Metal 构建和 AOT kernel 生成仍 blocked。
- lean Reference UNet 的真实权重加载、端到端最终 latent/GLB 等价和物理内存收益需要在有 Metal device 的 macOS 环境重新测量。

这些边界不影响该策略已经作为 macOS 默认路径之外的显式可选项提交，但在运行时验收完成前不标记为质量等价或性能定论。

## 后续门槛

1. MetalToolchain 恢复后执行 macOS Paint full replay。
2. 对 `default` 与 `quality` 记录 Peak Physical Footprint、MLX peak、总耗时、最终 latent/GLB hash 和纹理质量指标。
3. 通过端到端等价门槛后，再将同一策略下沉到共享 Runtime policy，而不是复制移动端实现。
