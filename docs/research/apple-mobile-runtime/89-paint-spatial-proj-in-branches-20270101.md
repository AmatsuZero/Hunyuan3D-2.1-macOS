# Paint：三个 CFG branch 的 spatial `proj_in` 对照（2027-01-01）

**Verified**：在研究 #88 的独立 `proj_in` 重放之后，本轮将同一个冻结第 4 步的首个 spatial `proj_in` 扩展到三个 CFG branch。macOS BlockParity 和 iPhoneOS MemoryProbe 使用相同的 `norm`、权重、条件和 `latent_3`，各自完成 3/3 branch。

| branch | Mac/iPhone 位差 | NRMSE | cosine |
| --- | ---: | ---: | ---: |
| unconditioned | 22,565 | `0.0000125199` | `0.9999999999` |
| reference | 22,565 | `0.0000125199` | `0.9999999999` |
| full | 22,565 | `0.0000125199` | `0.9999999999` |

**Verified**：三路的 `proj_in` 差异完全相同；每台设备内三路的 `proj_in` 也逐位一致，因为这个投影发生在首个 cross-attention 条件真正参与之前。新增 all-branch 探针与旧 branch 0 探针在 Mac 和 iPhone 上的 `model_input`、`timestep`、`noise_4`、`guided_4` 和 branch 0 `proj_in` 均逐位一致。

**Documented**：[逐项 JSON、哈希、回执与遥测](89-paint-spatial-proj-in-branches-20270101.json)。iPhone 16 Pro Max UUID 为 `F39AF01E-0FEC-40BB-AFD5-A8E015466955`；无内存告警，释放后 `mlxCacheBytes=0`，峰值采样 footprint 约 1,679.96 MiB。

**Verified**：离线逐位复现了两端的 CFG 合成。将 iPhone 的最终 `full` 噪声换成 Mac 对应结果，`guided_4` NRMSE 从 `0.0027188` 降到 `0.0017267`；换 `unconditioned` 降到 `0.0021951`；换 `reference` 后是 `0.0027159`。这些对照仅替换 UNet 完成后的噪声。

**Blocked**：本轮仍未改变默认 Paint，也没有证明单独修复该 matmul 会让连续轨迹通过。下一步可以用 Mac 三路 `proj_in` 作为显式替换输入做冻结 step 敏感性实验，再决定是否需要 Metal kernel 级修复。
