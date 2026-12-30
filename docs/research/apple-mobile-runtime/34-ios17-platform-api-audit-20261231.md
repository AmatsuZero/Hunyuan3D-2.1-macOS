# iOS 17 平台 API 审计（2026-12-31）

## 结论

状态为 **Verified（源码审计）**。

`Hunyuan3DKit/Package.swift` 声明 `.iOS(.v17)`。对当前 Swift 源码和资源加载路径的扫描没有发现 iOS 18 专有 API 或必须提高最低系统版本的调用。

当前使用的 Apple 平台框架为：

- Foundation
- CoreGraphics
- Metal
- Accelerate（TextureProcessing target）
- simd
- MLX / MLXNN

当前代码没有 `@available(iOS 18, *)`、`#available(iOS 18, *)` 或 iOS 18-only UIKit/SwiftUI API。Metal rasterizer 在 Simulator 上显式 fail-fast，要求实体 iOS 设备，这属于运行能力边界，不是系统版本边界。

## 证据

- `Hunyuan3DKit/Package.swift` 的最低平台为 macOS 14、iOS 17、visionOS 1。
- `rg` 扫描 `Hunyuan3DKit/Sources` 未发现 iOS 18 可用性标记或 iOS 18 专有框架调用。
- `swiftc -parse` 已覆盖当前 Swift 源码。

## 线上建议

可以继续以 iOS 17 作为 Hunyuan3DKit 的最低部署版本。完整 App Store 交付仍需单独完成宿主与内嵌 framework 的 `MinimumOSVersion`、`LC_BUILD_VERSION` 和真实 Archive Validate App 检查，不能用 vtool 强改 minos 作为交付方案。
