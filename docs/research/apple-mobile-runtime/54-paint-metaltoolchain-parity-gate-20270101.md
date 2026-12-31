# Paint MetalToolchain parity gate (2027-01-01)

## 结论

- **Verified**：当前 checkout `4d5b3d0623338cfd5f7a4e65e64e1d990aa7af69` 使用 Xcode `27C47` / macOS `27.3.1` 的 MetalToolchain，分别生成 macOS 和 iphoneos 的 Paint `default.metallib`。
- **Verified**：同一份 `Hunyuan3DKit` 源码在 macOS arm64 (`arm64-apple-macos14.0`) 与 iPhoneOS arm64 (`arm64-apple-ios17.0`) 完成 `BlockParity` 构建，两个二进制均成功生成。
- **Verified**：构建使用本地缓存的 `mlx-swift 0.33.1` 与 `swift-numerics 1.1.1` checkout；没有下载或修改 `artifacts/` 下模型权重，也没有修改 macOS 默认 Python/MLX 入口。
- **Documented**：本门禁只证明 Metal AOT 资源和共享 Swift 包能在两端编译；它不替代真机完整 Paint 画质、设备内存或 App Store Archive 验收。

## 证据

新的 UUID 证据目录：

`experiments/apple-mobile-runtime/evidence/metaltoolchain-parity-gate-D6E2B9F2-D8AF-49E2-BBC8-81EE1BF78D55/`

包括 Metal / metallib 路径、SDK 版本、两端编译日志、两个 BlockParity 二进制、两个 AOT 资源、汇总 JSON 和 `SHA256SUMS.txt`。

| 产物 | SHA-256 |
|---|---|
| `default-iphoneos.metallib` | `4d8ae8c5046e27d248e4a706fbc4021a42cd317a682d9ddbd224553aa175b4fe` |
| `default-macos.metallib` | `c73fed6ba16f8f1c4c5f3377b63e2e6cdf3a64f0b423c50ce1777bfce5dfef31` |
| `BlockParity-iphoneos` | `ef187e64224f82fc4ea09ae4ed3188acedc2ffee224d78fdf0401b1ff0d7feb7` |
| `BlockParity-macos` | `2376911aeee185ea7af40ef3ba9aca857703979eeb5f3a8e44297ddf4840106a` |

命令：

```sh
bash Hunyuan3DKit/fixtures/build_paint_metallib.sh macos <evidence>/default-macos.metallib
bash Hunyuan3DKit/fixtures/build_paint_metallib.sh iphoneos <evidence>/default-iphoneos.metallib
MLX_SWIFT_METAL_MODE=resource bash Hunyuan3DKit/fixtures/build_blockparity_local.sh macos <evidence>/BlockParity-macos
MLX_SWIFT_METAL_MODE=resource bash Hunyuan3DKit/fixtures/build_blockparity_local.sh iphoneos <evidence>/BlockParity-iphoneos
```

## 边界

- **Verified**：MetalToolchain 组件当前可用，之前的工具链阻塞已解除。
- **Blocked**：GitHub required `build-kit` 仍受 Runner #17 checkout/mirror 网络错误阻塞；本地门禁不能替代 required CI。
- **In Progress**：同一阶段已启动新的 current-source iPhone 16 Pro Max Paint 回放，证据目录为 `experiments/apple-mobile-runtime/evidence/current-source-device-replay-238302BE-A2CE-4BA7-9CD1-840ACD6C4F40/`，等待终态回执。
