# Paint Engine 共享 API 边界（2026-12-31）

## 结论

状态为 **Verified（源码边界）**，运行时仍受 MetalToolchain 阻塞。

`Hunyuan3DKit` 现在公开以下跨平台入口：

- `PaintEngine.generate`
- `PaintEngine.Assets`
- `PaintEngine.Output`
- `PaintDINOCondition.Source`
- `PaintReferenceUNet.Source`
- `PaintInnerUNet.Source`
- `PaintTextureBaker.Atlas`

外部 App target 可以构造资产来源并调用共享 Paint 核心。Reference cache、Inner UNet sequential CFG、VAE decode、texture baking 和 PBR atlas 仍由包内实现负责，宿主不需要复制模型逻辑。

## 证据

- 提交 `9d8a3bf feat: expose shared Paint Engine package API`
- `swiftc -parse` 覆盖 `Hunyuan3DKit/Sources/**/*.swift`
- 两个构建脚本 `bash -n` 通过
- API 状态 JSON 已上传到 Drive

## 边界

本阶段没有宣称完整 Swift/MLX 链接、AOT Metal、macOS replay 或 iPhone/iPad replay 已通过。当前仍需 MetalToolchain、完整构建和真实设备回放来完成运行时验收。
