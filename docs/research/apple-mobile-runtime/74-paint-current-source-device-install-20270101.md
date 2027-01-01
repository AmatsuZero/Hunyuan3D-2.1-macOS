# Paint 当前源码装机与 GPU 烘焙冒烟（2027-01-01）

**Verified**：在 iPhone 16 Pro Max（iOS 27.3.1）重新构建、签名并原地更新安装了 `32e02b655d73bf2da8a723e698b47d1cb1382dd3` 的 MemoryProbe Increased。签名通过 `codesign --verify --strict --deep`，包保留 iOS 17.0 最低版本和 Increased Memory entitlement。安装前记录的 86 个 Documents 路径在安装后全部仍可枚举。构建时只在隔离副本将 SwiftPM 依赖改为同版本本地检出，未修改 Paint、MemoryProbe 或原生 wrapper 源码。

**Verified**：已装包上的 `--probe-paint-bake` 用合成 UV 四面体和 12 张固定 RGB8 视图完成 6 个视角的 GPU 光栅化、PBR 烘焙及 GLB 导出。真机运行 `DC4AEDDC-9076-4BA8-A8FC-353CD1939D72` 返回 `success/completed`；从启动 Paint 回调到成功回执约 3.139 秒，采样到的物理内存峰值为 463.35 MiB，热状态始终为 nominal，无内存告警。回读了颜色、材质、非空覆盖和 GLB；GLB 2.0 的两个内嵌 PNG 均为 1024×1024。

**Verified**：此前同包的旧 `--probe-rasterizer-fixture` 返回 `rasterizer_library_not_found`。该入口查找独立生成的 `Resources/rasterizer-ios.metallib`，这次签包只带 Paint 路径使用的 `default.metallib`。两次运行各用新 UUID；旧入口未执行 GPU，Paint 入口已通过。

**Documented**：[摘要 JSON](74-paint-current-source-device-install-20270101.json) 包含源码、二进制、Paint metallib、四项输出的哈希和原始证据目录。原始构建日志、依赖接线补丁、安装回执、输入生成脚本、运行 JSONL 和 GLB 保留在本地；签名材料与设备标识不公开。

**Blocked**：此轮只验证装机及固定视图烘焙，未重新跑完整去噪或 Aloe／Robot 的画质门槛。维持 [#13](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/13) 的验收状态；完整轨迹需等待能通过冻结双样本单步门槛的新候选。默认质量策略、q8 opt-in 及 #15／#16 的设备范围不变。
