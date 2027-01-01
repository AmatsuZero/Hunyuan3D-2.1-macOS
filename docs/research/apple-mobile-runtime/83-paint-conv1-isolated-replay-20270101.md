# Paint：冻结 conv1 孤立重放（2027-01-01）

**Verified**：使用同一份 FP16 `input`、`weight` 和 `bias`，macOS `BlockParity` 与采用当前源码构建的 iPhone 16 Pro Max 应用都完成了独立的 `conv2d + bias` 重放。Aloe 和 Robot 各使用新的真机 UUID；真机遥测均包含 `conv1_start`、`conv1_end` 和 `released`，释放时 MLX cache 为 0。

| 样本 | Mac / iPhone `pre_bias` 位差 | NRMSE | Mac / iPhone `conv1` 位差 | NRMSE |
| --- | ---: | ---: | ---: | ---: |
| Aloe | 148,705 / 15,728,640 | 0.0001011849 | 138,599 / 15,728,640 | 0.0001010404 |
| Robot | 188,763 / 15,728,640 | 0.0001624077 | 175,107 / 15,728,640 | 0.0001609178 |

**Verified**：在两个样本上，Mac 和 iPhone 的孤立输出分别与各自的 [完整 UNet trace](82-paint-iphone-conv1-boundary-20270101.md) 逐位一致。两端各自用保存的 FP16 偏置重建 `conv1`，也均逐位一致。首个图像支路的位差在加偏置前已经出现，且脱离完整网络仍可重现。

**Verified**：iOS 17.0 构建、签名、安装和 Mac 构建均通过。构建使用现有本地 mlx-swift checkout 与复用的 macOS `.venv`，没有重新下载 Python 依赖。新增入口保持显式 opt-in：`BlockParity --paint-conv1-frozen` 和 `--probe-paint-conv1-frozen`，没有改变默认 Paint、Quality/q8 策略或最低系统版本。

**Documented**：完整原始输出、遥测、回执、输入回读、SHA-256、构建日志和负向输出保护测试位于 `experiments/apple-mobile-runtime/evidence/paint-conv1-isolated-20270101-E74647ED-9F28-496E-84DA-381711393107/`。负向测试验证非法夹具不会发布输出，已有目标文件不会被覆盖。

**Hypothesis**：位差可能来自 MLX/Metal 选用的卷积路径或其数值实现。iPhone 签名包复用了 #82 的 metallib，Mac 本轮重新编译的包内库哈希与 #82 不同，但输出仍逐位复现；这些是包内资源的核验，运行时实际加载的库与执行的 kernel 仍待确认。

**Blocked**：#13 的完整真机双样本成品验收仍未完成；#15/#16 仍待对应设备。`q8` 继续 opt-in。
