# Paint MetalToolchain parity gate — 2026-12-31

## 结论

- **Verified**：Xcode `27.3` (`27C47`) 当前可解析 Apple MetalToolchain 的 `metal` 与 `metallib`。
- **Verified**：用当前 `origin/main` (`9f3dba14ca56c333c805f518d8d45adc52951ba0`) 的同一份 Hunyuan3DKit Metal 源码，macOS `default.metallib` 编译通过。
- **Verified**：同一份源码的 iPhoneOS 17 `default.metallib` 编译通过。
- **Verified**：`BlockParity` 使用本地 `mlx-swift 0.33.1` 与 `swift-numerics 1.1.1`，macOS arm64 编译通过。
- **Verified**：`BlockParity` 使用相同依赖，iPhoneOS arm64 / iOS 17 编译通过。

这组门禁只证明编译和资源产物可重建，不改变默认 Quality 策略，也不代表历史 dense baseline drift 已解决。q8 仍保持 opt-in。

## 产物与 SHA-256

| 目标 | 产物 | SHA-256 |
|---|---|---|
| macOS MetalLib | `/private/tmp/hy3d-paint-gate-macos.metallib` | `c73fed6ba16f8f1c4c5f3377b63e2e6cdf3a64f0b423c50ce1777bfce5dfef31` |
| iPhoneOS MetalLib | `/private/tmp/hy3d-paint-gate-iphoneos.metallib` | `4d8ae8c5046e27d248e4a706fbc4021a42cd317a682d9ddbd224553aa175b4fe` |
| macOS BlockParity | `/private/tmp/hy3d-blockparity-gate-macos` | `ef928059e047a76665c7683c1d35857985b3a1ac04a1f792e9d3810c136e703b` |
| iPhoneOS BlockParity | `/private/tmp/hy3d-blockparity-gate-iphoneos` | `045de7a8e4fa22d01ea0d480f7a8bf3f50c5a9040b0905a64ca0dea891b4b440` |

原始日志、退出码和 hash 文件保存在：

`experiments/apple-mobile-runtime/evidence/paint-metaltoolchain-gate-CB9F3741-E5DF-4F20-B3FF-B0B884A0E41F/`

## 可重建命令

```sh
bash Hunyuan3DKit/fixtures/build_paint_metallib.sh \
  macos /private/tmp/hy3d-paint-gate-macos.metallib

bash Hunyuan3DKit/fixtures/build_paint_metallib.sh \
  iphoneos /private/tmp/hy3d-paint-gate-iphoneos.metallib

MLX_SWIFT_CHECKOUT="$HOME/Library/Caches/org.swift.swiftpm/checkouts/mlx-swift" \
SWIFT_NUMERICS_CHECKOUT="$HOME/Library/Caches/org.swift.swiftpm/checkouts/swift-numerics" \
bash Hunyuan3DKit/fixtures/build_blockparity_local.sh \
  macos /private/tmp/hy3d-blockparity-gate-macos

MLX_SWIFT_CHECKOUT="$HOME/Library/Caches/org.swift.swiftpm/checkouts/mlx-swift" \
SWIFT_NUMERICS_CHECKOUT="$HOME/Library/Caches/org.swift.swiftpm/checkouts/swift-numerics" \
bash Hunyuan3DKit/fixtures/build_blockparity_local.sh \
  iphoneos /private/tmp/hy3d-blockparity-gate-iphoneos
```

## 当前边界

- **Verified**：签名身份和 CoreDevice 已恢复；iPhone 16 Pro Max 为 connected，当前设备 UUID 为 `00008140-0008703436D3001C`。
- **Verified**：已有 current-source iPhone 16 Pro Max Paint replay 成功，最新控制回放为 `D7B7B34D-B0F7-44FA-A328-6E6761701233`。
- **Hypothesis**：历史 dense baseline 与 current dense 的第一处严格 trajectory mismatch 仍是 `guided_11`，根因尚未定位到具体 attention / feed-forward / kernel。
- **Documented**：#24 的 Balanced 组合仍缺少独立的有损容差与组合收益验收，因此暂不能把 macOS 策略 issue 标记为 Done。
