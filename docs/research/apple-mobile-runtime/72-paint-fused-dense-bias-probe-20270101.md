# Paint fused dense bias 对照（2027-01-01）

**Verified**：从 `3b9b655fd18b2ae3f561e0bbbc2574cfd10b9aa5` 复制源码到隔离临时目录，只增加诊断开关，不修改生产源码。使用现有 macOS MetalToolchain（`metal 32023.928`）编译新的 `BlockParity`，在 Apple M5 Pro 的 `Device(gpu, 0)` 上运行 Aloe 与 Robot 的冻结 Python Quality 输入，固定 `latent_13`，只重放 Inner UNet step index 14。每个样本运行 fused、fused repeat、仅 timestep embedding 拆分、仅 ResNet `time_emb_proj` 拆分和两者同时拆分，共 10 次 guarded replay，全部退出码为 0。

诊断比较的是 `addMM(bias, x, weight.T)` 与 `matmul(x, weight.T) + bias`。每次回放覆盖 24 个 dense key，每个 key 调用 3 次，共 72 次。embedding、ResNet 与联合模式分别拆分 6、66、72 次。每次原始守卫日志有 71 条完整算子记录，另一条被遥测交错分断；分析时拼回该行，原始日志保留。fused repeat 的 `model_input`、`timestep`、`noise_14` 和 `guided_14` 四个张量在两例中均逐位一致，证明该 Mac GPU 回放本身稳定。

| 模式 | Aloe guided NRMSE | Aloe cosine | Robot guided NRMSE | Robot cosine |
| --- | ---: | ---: | ---: | ---: |
| fused | 0.014619224 | 0.9998931428 | 0.015918114 | 0.9998733094 |
| embedding | 0.014546488 | 0.9998941973 | 0.015938619 | 0.9998729759 |
| resnet | 0.014598314 | 0.9998934471 | 0.015911326 | 0.9998734148 |
| both | 0.014601846 | 0.9998933962 | 0.015904790 | 0.9998735181 |

**Verified**：三个干预结果都没有达到 `guided NRMSE ≤ 0.01` 且 `cosine ≥ 0.9999` 的门槛。Aloe 最好的是 embedding 拆分，Robot 最好的是 both 拆分，但改善幅度很小，且两例仍然超限。这三个改动都不足以修复本次冻结单步的偏差；历史 baseline 漂移的根因仍未定位。

**Verified**：每次回放的峰值物理 footprint 约为 1.92–2.25 GiB，MLX peak 约为 2.12–2.16 GiB。这是 macOS 单步诊断测量，不是 iPhone 内存验收数据。

**Documented**：生产源码、默认 Quality 策略和 q8 opt-in 均未修改。下一步用同一冻结输入检查 Swift 的 GroupNorm 与第二个 down block 的 ResNet 边界。

**Blocked**：这项实验只覆盖 macOS 冻结单步，没有完成完整 15 步真机画质验收；Issue [#13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 继续开放，#15/#16 的硬件门槛也未改变。

**Verified**：同一提交还独立通过 macOS 和 iPhoneOS 的六项编译检查：每个平台各编译独立 Paint metallib、默认模式 BlockParity 和 resource 模式 BlockParity。默认模式只在 MLX bundle 包含默认 metallib；resource 模式在同一平台将 SHA-256 一致的 metallib 注入 Hunyuan3DKit 和 MLX bundle。Mach-O 的最低系统版本分别为 macOS 14.0 和 iOS 17.0。这项编译检查未执行 GPU 回放、签名或安装。

**Documented**：逐项数据和编译回执见 [72-paint-fused-dense-bias-probe-20270101.json](72-paint-fused-dense-bias-probe-20270101.json)。原始回放张量、守卫日志、源码补丁和 Metal 构建产物已保存在该 JSON 所列的本地 UUID 证据目录，供重建核验。
