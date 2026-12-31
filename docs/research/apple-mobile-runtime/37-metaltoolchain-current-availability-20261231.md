# Metal Toolchain 当前可用性复核（2026-12-31）

## 结论

**Verified。** Xcode 27.3 的 Metal Toolchain 已安装并已挂载在系统 cryptex 中。当前普通 shell 中 `xcrun --find metallib` 仍失败，原因是 `xcrun` 没有把 cryptex 内的工具路径暴露出来，不是组件缺失。

截图中的 `Metal Toolchain 27.3` 与本地检查一致。当前挂载路径为：

```text
/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.3.47.0.qCWPXo/Metal.xctoolchain
```

该目录包含可执行的 `metal` 和 `metallib`。使用绝对路径后，项目的五个 MSL 源文件分别成功编译为 AIR，并成功链接出 macOS 和 iPhoneOS 两个 `default.metallib`。

## 证据

| 检查 | 结果 | 分类 |
| --- | --- | --- |
| `xcodebuild -version` | `Xcode 27.3`, `27C47` | Verified |
| `xcrun --find metal` | 返回 Xcode 默认工具链的 `metal` | Verified |
| `xcrun --find metallib` | 失败，提示 `missing Metal Toolchain` | Verified / tool discovery defect |
| cryptex `metal` / `metallib` | 两者存在且可执行 | Verified |
| `build_paint_metallib.sh macos` | 成功，MetalLib version 1.2.7 | Verified |
| `build_paint_metallib.sh iphoneos` | 成功，MetalLib version 1.2.7 | Verified |

原始日志：

```text
experiments/apple-mobile-runtime/evidence/metaltoolchain-recheck-20261231.log
```

生成文件只写入 `/tmp/hy3d-metaltoolchain-recheck-20261231/`，没有写入或追踪仓库中的二进制文件。

## 影响与后续

此前 `30-paint-engine-port-status-20261231.md` 和 `36-runtime-blocker-classification-20261231.md` 中把 MetalToolchain 记为“缺失/下载阻塞”的描述，只适用于复核前的旧状态。当前应改读为：

- **Metal 编译能力已恢复并验证。**
- **`xcrun` 工具发现仍是主机集成问题。** 构建脚本已经支持 `METAL_TOOL` 和 `METALLIB_TOOL` 绝对路径，因此可以继续本地构建和验收。
- Apple MobileAsset catalog 下载失败仍需保留为历史证据，但不再阻塞当前 MSL 编译。

下一步继续处理 q8 Paint 的真实数值分歧。MetalToolchain 不再是当前质量门禁的阻塞项。
