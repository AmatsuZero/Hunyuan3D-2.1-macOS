# Paint Reference 与 Multiview 注意力边界对照

日期：2027-01-02 · Milestone #8 · Issue #13

**Verified**：在 Robot 冻结第 4 步、首个空间 Transformer（`down_0_0_0`）的完整条件分支（CFG 2），Mac 与 iPhone 16 Pro Max 的 Reference cache 输入和两路注意力共用的 `norm1` 输出逐位相同。Reference 和 Multiview 最早的已采样差异均出现在 Q/K/V 投影；到 SDPA 输出时，跨端 NRMSE 增至约 0.00049。Multiview 的投影差异早于 RoPE。

**Verified**：相同候选构建开启 trace 后，每端新增 16 个张量，原 46 个张量与同端关闭 trace 的对照逐位相同。两端未开启 trace 的结果也逐位复现研究 #94 中各自的默认调度对照。两次 iPhone 回放都完成三个 CFG 分支、未收到内存告警，且释放后 MLX 缓存为零。

## 实验设置

基线源码为 `0c55c6c42a570db8a083a783e4639e54eb7e05fa`，候选源码差异记录在证据目录的 `build-BA0110F5-2CD9-4831-886B-B34CF9B1412D/candidate.patch`。两端均使用默认 MLX 调度、`MLX_CONV_WINOGRAD=0`；复用研究 #94 的冻结轨迹、空间 `proj_in` 和 Self Attention Q/K/V donor。比较器核验真机 fixture 回读哈希、三路实际消费的空间投影以及选中分支实际消费的 Q/K/V。Reference 和 Multiview 使用各设备本机计算结果，没有替换这两路的输入或输出。本轮没有采集 Metal 内核的 dispatch 标签。

| 采样点 | Mac → iPhone NRMSE |
| --- | ---: |
| Reference cache 输入、`norm1` | 0（逐位一致） |
| Reference Q/K/V（两路 V） | 0.000012990–0.000013603 |
| Reference albedo / material SDPA | 0.000487639 / 0.000485764 |
| Reference albedo / material 输出投影 | 0.000453495 / 0.000451095 |
| Multiview Q/K/V | 0.000013143–0.000013515 |
| Multiview RoPE 后 Q/K | 0.000014172 / 0.000014063 |
| Multiview SDPA / 输出投影 | 0.000485140 / 0.000501018 |
| `guided_4` | 0.002727710（与 #94 默认调度对照逐位一致） |

**Verified**：macOS BlockParity、iPhoneOS BlockParity、unsigned iPhoneOS MemoryProbe 和两端独立 Paint `metallib` 均构建成功；签名候选安装到 iPhone 16 Pro Max，最低系统版本仍为 iOS 17.0。CLI 对超出范围的 CFG 3 拒绝生成输出。

## 复核

**Documented**：macOS 使用 `--trace-first-spatial-transformer-refmv=2`，对照使用 `--trace-first-spatial-transformer=2`；两者均保留已固定的空间投影和 Self Attention Q/K/V。真机在相同配置中只切换 `traceFirstReferenceMultiview`。使用 [compare.py](../../../experiments/apple-mobile-runtime/paint-reference-multiview/compare.py) 的 `--mac-control`、`--mac-trace`、`--iphone-control`、`--iphone-trace`、`--prior-mac`、`--prior-iphone` 传入六个目录，`--output` 指定一个新 JSON 文件。历史 Mac 对照用 #94 的 `mac-auto`。

- [指标、张量 SHA-256 和真机 UUID](96-paint-reference-multiview-boundary-20270102.json)
- 本地原始证据目录：`experiments/apple-mobile-runtime/evidence/paint-reference-multiview-15A28E1F-F00B-4905-904F-BC0FB12AFE48/`
- 真机对照 UUID：`0A4BB6F7-23DA-441D-A11A-476DF63A3154`；trace UUID：`D86A6BD9-F226-4BA2-B5B7-DDDB99F57125`。证据目录保留两次回读的原始张量、日志、遥测、哈希以及候选构建回执。

**Blocked**：本轮范围仅覆盖单样本、单冻结步的采样诊断，不能判定 Reference 或 Multiview 各自对整步误差的因果贡献。下一步分别和联合替换这两路增量，对照 donor 实际消费及整步输出，再决定是否进入双样本 15 步和 PBR 成品验收。默认 Quality 与 q8 opt-in 策略保持不变。
