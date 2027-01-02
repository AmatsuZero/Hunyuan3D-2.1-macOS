# MemoryProbe · iPhone/iPad 物理内存与 GPU 验证

最小 iOS App 固定使用 `mlx-swift 0.33.1`。Baseline 和 Increased 用同一 bundle ID、源码和优化级别，Increased 额外请求 `increased-memory-limit`。原始蓝图中的 extended virtual addressing 不用于这两组实验。实际签入的 entitlement 由 `codesign` 复核。

## 构建与签名

使用包含 Metal Toolchain 组件的 Xcode。Hunyuan3DKit 把 `.metal` 源码作为资源复制，普通无签名构建不保证内含可供完整 Paint 使用的 AOT 库。

```sh
probe=experiments/apple-mobile-runtime/memory-probe
xcodegen generate --spec "$probe/project.yml" --project "$probe"
xcodebuild -project "$probe/MemoryProbe.xcodeproj" -scheme MemoryProbeBaseline \
  -configuration Baseline -sdk iphoneos -destination 'generic/platform=iOS' \
  -derivedDataPath "$probe/evidence/baseline-build" CODE_SIGNING_ALLOWED=NO build
```

完整 Paint 验收用 `MemoryProbeIncreased` / `Increased` 进行上述无签名构建，再把输出复制到一个新的 App 路径并注入 iPhoneOS Paint 库：

```sh
"$probe/prepare_paint_app.sh" "$DERIVED_DATA/Build/Products/Increased-iphoneos/MemoryProbe.app" \
  "$RUN/MemoryProbePaint.app"
```

`$DERIVED_DATA` 是无签名构建目录，`$RUN` 是已创建的本次验收目录。脚本从当前源码编译 Paint 核函数，检查普通和条件 rasterizer 的入口，再只写入副本的 `Hunyuan3DKit_Hunyuan3DKit.bundle/default.metallib`。它保留 `mlx-swift_Cmlx.bundle/default.metallib` 的原始字节并输出两份哈希；两库同名，内容不能互换。对准备好的副本签名后再安装。

无签名编译通过后，用有该 bundle ID 授权的 Development Team 签名。用 `MemoryProbeBaseline` / `Baseline` 和 `MemoryProbeIncreased` / `Increased` 分别构建，指定设备 destination 和不同的 derived data 目录。Baseline 可通过 `sign_local_baseline.py UNSIGNED_APP FRESH_SIGNED_APP DEVICE_DETAILS_JSON` 复用已有开发签名。Increased 可使用已登录 Xcode 的个人团队自动签名。指定 `DEVELOPMENT_TEAM`、`CODE_SIGN_STYLE=Automatic` 和目标设备，并传 `-allowProvisioningUpdates`；需要注册目标设备时再传 `-allowProvisioningDeviceRegistration`。手动签名时，先准备覆盖该 App ID、目标设备和开发证书并授权 Increased Memory Limit 的 development profile，再将命令中的 `<TEAM_ID>` 和 `<PROFILE_NAME>` 替换为实际配置。

```sh
xcodebuild -project "$probe/MemoryProbe.xcodeproj" -scheme MemoryProbeIncreased \
  -configuration Increased -sdk iphoneos -destination "platform=iOS,id=$DEVICE_UDID" \
  -derivedDataPath /tmp/hunyuan-memoryprobe-increased-signed \
  CODE_SIGN_STYLE=Manual DEVELOPMENT_TEAM='<TEAM_ID>' \
  CODE_SIGN_IDENTITY='Apple Development' PROVISIONING_PROFILE_SPECIFIER='<PROFILE_NAME>' build
codesign --verify --strict --deep "$APP_PATH"
codesign -d --entitlements :- "$APP_PATH" 2>/dev/null | \
  plutil -extract 'com\.apple\.developer\.kernel\.increased-memory-limit' raw -
```

```sh
xcrun devicectl device install app --device "$DEVICE" "$APP_PATH"
xcrun devicectl device process launch --device "$DEVICE" \
  org.hunyuan3d.experiments.MemoryProbe --probe-cpu
```

同样可传 `--probe-mlx` 或 `--probe-thermal`，也可在 App 内分别运行 CPU、两种 Metal buffer、MLX 回收和 FP16 MatMul 测试。两组用同一真机、相同温度起点与前台条件，每次独立启动。JSONL 逐条同步写入 Documents，可以通过 App 的分享入口复制，或用 devicectl 读取 App data container 的 Documents。峰值、结束状态和释放后值随运行记录；如果系统实际终止了进程，要用对应的设备 Jetsam 事件复核终止原因和额度。

默认使用安全分配探测。独立额度试验通过 `--probe-jetsam` 显式启动，其停止条件允许测试进程被系统结束。采集最后一条 JSONL 与匹配的系统崩溃事件，区分最后成功采样、实时余量和系统终止原因。

个人团队的独立测试 App 启动后，用 `collect_device.py --device-details DEVICE_DETAILS_JSON --evidence FRESH_DIR --probe cpu --bundle-id org.hunyuan3d.experiments.MemoryProbe.personal` 采集安全 CPU 探测。对已有 Baseline App 运行同一命令时省略 `--bundle-id`，使用另一个结果目录。设备详情由 `xcrun devicectl device info details --device DEVICE --json-output DEVICE_DETAILS_JSON` 获取。

## iPhone 上的 Paint 验收

`paint-engine` 直接调用 Mac 共用的 `PaintEngineFixture`，从已展开 UV 的白模、RGBA 前景和初始噪声生成 PBR GLB。两种分段模式用于定位差异。`paint-bake` 从 UV 网格和 12 张视图开始烘焙。`paint-trajectory` 用 Python 冻结条件，顺序执行三路 CFG，按阶段加载 Inner UNet。

先按 [Hunyuan3DKit 夹具说明](../../../Hunyuan3DKit/README.md#bake-six-fixed-view-pairs-into-a-pbr-glb) 生成 `FIXTURE` 和 Mac 对照目录 `BAKE`。设备上安装使用 `MTL_FAST_MATH=NO` 构建的 Increased 签名包，验签后设置 `DEVICE` 和 `BUNDLE`。以下命令从仓库根目录运行。每次使用新 UUID，保持 App 在前台，上一轮收到终态回执后再启动下一轮。

```sh
MODE=paint-bake
ID=$(uuidgen)
REMOTE="Documents/$MODE-$ID"
RESULT=$(mktemp -d)
xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$BUNDLE" --source "$FIXTURE" --destination "$REMOTE/fixture"
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing \
  "$BUNDLE" -- "$ID" "--probe-$MODE"
xcrun devicectl device info files --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$BUNDLE" --subdirectory "$REMOTE" --no-recurse
```

重复最后一条命令，待 `receipt.json` 出现后取回证据。先核对状态，再处理输出。采样目标为 50 ms，检查点会同步写盘。回执可能为 `success`、`stopped` 或 `failed`。缺少回执时保留现场，根据系统日志判断原因。

```sh
pull_paint() {
  xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
    --domain-identifier "$BUNDLE" --source "$REMOTE/$1" --destination "$RESULT/$1"
}
(
  set -eu
  pull_paint receipt.json
  pull_paint telemetry.jsonl
  jq -e '.status == "success"' "$RESULT/receipt.json"
  pull_paint output
  if [ "$MODE" = paint-bake ]; then
    python -B Hunyuan3DKit/fixtures/paint_bake.py verify "$FIXTURE" "$RESULT/output"
    for file in albedo.rgb8 material.rgb8 coverage.u8 paint.glb; do
      cmp "$BAKE/$file" "$RESULT/output/$file"
    done
  else
    python -B Hunyuan3DKit/fixtures/paint_denoise.py "$ORACLE" "$RESULT/output/trajectory.safetensors"
  fi
)
```

回放去噪时，按 [条件捕获说明](../../../Hunyuan3DKit/README.md#paint-denoising-parity) 生成 `conditions.safetensors` 和 `ORACLE`。在新的 `FIXTURE` 目录中只放 `conditions.safetensors` 和下列 `assets.json`。模型与调度配置在设备 App 的 Documents 中预先放置一次，示例使用 `Documents/paint-assets`。文件名分别对应 `paint-inner-unet-fp16.safetensors` 和 `scheduler_config.json`。两条路径都相对于设备上的 fixture 目录。将第一行改为 `MODE=paint-trajectory` 再执行上传和启动。回放比较器逐步核对 75 个指标，并检查时间步与 sigma。

```json
{
  "inner_unet": "../../paint-assets/paint-inner-unet-fp16.safetensors",
  "scheduler": "../../paint-assets/scheduler_config.json"
}
```

完整生成时，按 [独立引擎说明](../../../Hunyuan3DKit/README.md#independent-paint-engine) 生成 `FIXTURE="$RUN/engine-input"`，设置 `ORACLE="$RUN/inputs/python-output.safetensors"`。使用受信的本地模型和小型夹具。将八个资产放入 App 的 `Documents/paint-assets`，按设备文件名写入 `$FIXTURE/assets.json`。路径相对于设备上的 fixture，解析后必须落在 Documents 内。夹具使用普通文件。

```json
{
  "vae": "../../paint-assets/vae.safetensors",
  "vae_config": "../../paint-assets/vae_config.json",
  "dino": "../../paint-assets/dino.safetensors",
  "dino_config": "../../paint-assets/dino_config.json",
  "conditions": "../../paint-assets/conditions.safetensors",
  "reference_unet": "../../paint-assets/reference_unet.safetensors",
  "inner_unet": "../../paint-assets/inner_unet.safetensors",
  "scheduler": "../../paint-assets/scheduler.json"
}
```

用 `MODE=paint-engine` 执行上传、启动和取回。成功时 `output` 包含 47 个键的轨迹、条件快照、末步与 12 张视图、两个图集、覆盖掩码和 GLB。分别保存轨迹和下列逐位诊断的退出码与 JSON。设备有浮点差异时，继续按 [画质门槛](https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/wiki/Paint-Engine-Alpha#如何判断通过) 检查末步、图集、接缝和内嵌像素。

```sh
python -B Hunyuan3DKit/fixtures/paint_engine.py compare "$RUN/inputs" "$FIXTURE" \
  "$RESULT/output" --reference-coverage "$REFERENCE_COVERAGE"
```

`REFERENCE_COVERAGE` 指向对应 Python 烘焙产生的 `coverage.u8`。去噪和完整生成要求预检时可用内存至少 5,500 MiB，运行检查点低于 512 MiB 时停止。烘焙使用 384 MiB 保护线。收到内存告警、检查点进入 critical 热状态、离开前台或点击取消后在检查点停止。输入和终态记录按 UUID 隔离，只有收到成功回执才采用该目录的结果。

### 冻结单步去噪诊断

复用已装载的 dense Inner UNet 和 scheduler。这个独立入口固定 Python 的条件和前一步 latent，只跑一个指定 step 的三个顺序 CFG 分支，不生成图集或 GLB。每次使用新的 UUID，在 App 数据容器内准备 `Documents/paint-frozen-step-<UUID>/fixture/`：

- `conditions.safetensors`：Python Quality 条件。
- `frozen-trajectory.safetensors`：同一份 Python Quality 参考轨迹，供第 1–14 步读取上一步 latent；第 0 步使用初始条件。
- `assets.json`：`inner_unet` 和 `scheduler` 的相对路径，解析后必须留在 App 的 `Documents` 下。
- `frozen-step.json`：例如 `{"step":11,"traceFirstResNet":true}`。从 0 编号，可选步号为 0–14；设为 `false` 时仅保存单步基本张量。

```bash
xcrun devicectl device process launch --device "$device" "$bundle" -- "$uuid" --probe-paint-frozen-step
```

等 `receipt.json` 发布后，回读 `telemetry.jsonl` 和 `output/frozen-step.safetensors`。成功回执包含 UUID、步号和 trace 开关；遥测应有该步的三个 CFG 完成事件和最终 `released`。`traceFirstResNet=true` 额外保存无条件分支的首个 ResNet 和空间投影观测点，每个样本的输出约 215 MiB。该诊断不替代 15 步轨迹与双样本完整 Paint 验收，不复用已有输出的 UUID。

### 冻结首个 ResNet 的 conv1

这个诊断只运行一次卷积和一次偏置相加。输入为同一份 FP16 safetensors，键为 `input`（NHWC，`[12,64,64,320]`）、`weight`（OHWI，`[320,3,3,320]`）和 `bias`（`[320]`）。macOS 与 iPhone 使用相同的夹具，输出键为 `pre_bias` 和 `conv1`。

```sh
BlockParity --paint-conv1-frozen conv1.safetensors new-output.safetensors
xcrun devicectl device process launch --device "$device" "$bundle" -- "$uuid" --probe-paint-conv1-frozen
```

真机每次用新 UUID，将夹具放入 `Documents/paint-conv1-frozen-<UUID>/fixture/conv1.safetensors`。取回 `receipt.json`、`telemetry.jsonl` 和 `output/conv1.safetensors`，核对回执 UUID 与 `status=success`，并在遥测中查找 `conv1_start`、`conv1_end` 和 `released`。与各平台完整 UNet trace 对照即可判断差异能否脱离完整网络重现。

### 单轮去噪中断测试

沿用完整生成的输入和 `Documents/paint-engine-$ID` 目录，每次使用新 UUID。以下命令在去噪开始时通过现有监听器处理测试通知。将最后一个参数换成 `--probe-paint-engine-test-cancel` 可调用取消按钮的处理函数。

```sh
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing \
  "$BUNDLE" -- "$ID" --probe-paint-engine-test-warning
```

检查 `test_request_warning` 或 `test_request_cancel` 后的停止回执。只有首个停止请求来自注入时，`injected` 才会与 `testStop` 相同。预期 `status=stopped`，对应原因为 `memoryWarning` 或 `userCancelled`。告警标志应持续到 `released`，所有停止均要求释放后 MLX 缓存为零、目录中仅有夹具、遥测和回执。验证上一轮 GLB 的摘要。单独记录注入、系统自然告警、实际按钮点击与切后台结果。

### 同一进程连续生成三轮

用相同的完整引擎夹具准备三个目录，八个资产共用一份。只启动一次 App，保持前台。每轮单独预检和释放，沿用上面的内存及热状态门槛。任一轮停止或失败后，后续轮次跳过。

```sh
ID1=$(uuidgen)
ID2=$(uuidgen)
ID3=$(uuidgen)
RESULT=$(mktemp -d)
(
  set -eu
  for ID in "$ID1" "$ID2" "$ID3"; do
    xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
      --domain-identifier "$BUNDLE" --source "$FIXTURE" --destination "Documents/paint-engine-$ID/fixture"
  done
  xcrun devicectl device process launch --device "$DEVICE" --terminate-existing \
    "$BUNDLE" -- "$ID1" "$ID2" "$ID3" --probe-paint-engine-series
)
```

按启动顺序检查每个目录。出现终态回执后，用前面的 `pull_paint` 逐轮取回文件。若本轮停止或失败，核对设备上本轮没有 `output`、后续目录只有 `fixture`，保留设备目录清单。

```sh
(
  set -eu
  ID="$ID1"  # 后两轮依次使用 ID2、ID3
  REMOTE="Documents/paint-engine-$ID"
  RESULT="$RESULT/paint-engine-$ID"
  mkdir "$RESULT"
  pull_paint receipt.json
  pull_paint telemetry.jsonl
  if jq -e '.status == "success"' "$RESULT/receipt.json"; then
    pull_paint output
  fi
)
```

用 Python 3.11 或更新版本按原顺序传入三个路径，跳过的轮次允许目录缺失。汇总器核对进程、批次、运行顺序、45 次分支完成事件、释放记录及七件输出，记录热状态、内存和文件 SHA-256。三轮都成功才返回 0。停止、失败或证据异常时返回 1，保留已完成轮次。对每次成功的结果另行执行上面的轨迹和画质检查。

```sh
python -B experiments/apple-mobile-runtime/memory-probe/summarize_paint_series.py \
  "$RESULT/paint-engine-$ID1" "$RESULT/paint-engine-$ID2" "$RESULT/paint-engine-$ID3" \
  > "$RESULT/resources.json"
```

## 证据状态

- **Verified**。项目生成、iOS 17 部署目标的 Baseline 和 Increased 链接，以及本地开发 Baseline 签名通过。当前工程以工作树中的 Hunyuan3DKit 和远程锁定的 mlx-swift 0.33.1 复现了 Increased 无签名构建。见 Baseline 真机单块构建 (`evidence/device-block-parity-01/build.log` in the research worktree) 和 Increased 无签名构建 (`evidence/increased-final-unsigned-build.log` in the research worktree)。
- **Verified**。设备枚举发现 iPhone 16 Pro Max 已连接，iPhone 17 Pro Max 不可用，当前无物理 iPad。见 设备预检 (`../metal-poc/round2/device-preflight.log` in the research worktree)。
- **Verified**。iPhone 16 Pro Max 的 CPU 安全探测达到约 2,580 MiB。同步释放后 MLX active/cache 均归零，进程占用 172.42 → 21.00 MiB。120 秒 FP16 MatMul 完成 965 次，开始和结束均为 serious，期间采到 fair 和 serious。冷机升温及端到端模型吞吐继续单测。见 CPU (`evidence/device-baseline-02/cpu.jsonl` in the research worktree)、MLX 回收 (`evidence/device-baseline-03/mlx.jsonl` in the research worktree) 和 持续 GPU (`evidence/device-baseline-02/thermal.jsonl` in the research worktree)。
- **Verified**。北京时间 2026 年 12 月 28 日 17:51:06，显式上限探测提交下一块前最后成功采样为 3,349.43 MiB，报告的剩余额度 26.57 MiB，随后进程消失。两项相加得到约 3,376 MiB 的瞬时预算估计。当天 19:40 再次枚举设备可读崩溃目录，仍只发现早于探测的 Jetsam 记录。实际终止原因和精确系统额度为 **Blocked**。见 上限 JSONL (`evidence/device-jetsam-01/jetsam.jsonl` in the research worktree)、进程回执 (`evidence/device-jetsam-01/process-check.json` in the research worktree)、19:40 回执 (`evidence/device-jetsam-01/final-system-crashlogs-check.json` in the research worktree) 和 [Apple API 口径](https://developer.apple.com/documentation/os/os_proc_available_memory)。
- **Verified**。同一 iPhone 加载 iOS 17 AOT 库并确认四个预期函数名。传 `--probe-rasterizer-fixture` 后，在 3×3 输出中提交三 pass，校验覆盖、等深择面和重心坐标。见 加载回执 (`evidence/device-rasterizer-02/rasterizer.jsonl` in the research worktree) 与 fixture JSONL (`evidence/device-rasterizer-fixture-01/rasterizer-fixture.jsonl` in the research worktree)。
- **Verified**。同一 iPhone 用共享 Swift 包跑通真实权重的 Shape MoE 和 Paint 单块，与 Python 的 NRMSE 为 0.001801 / 0.000614。权重由 CoreDevice 传入 app 数据目录，运行时离线。见 真机单块对照 (`evidence/device-block-parity-01/parity.json` in the research worktree)。
- **Verified（个人团队签名和安装）**。2026 年 12 月 28 日，Xcode 自动签名为独立测试 bundle ID `org.hunyuan3d.experiments.MemoryProbe.personal` 配置了开发签名。描述文件覆盖 iPhone 16 Pro Max，描述文件与 App 签名均包含 `increased-memory-limit`，有效期至 2027 年 1 月 4 日 22:26（北京时间）。真机安装及 App 数据容器检查通过。见 签名 (`evidence/personal-increased-ipEH2U/signing.json` in the research worktree)、安装 (`evidence/personal-increased-ipEH2U/install.json` in the research worktree) 和 容器检查 (`evidence/personal-increased-ipEH2U/app-container-check.json` in the research worktree)。
- **Verified（个人团队安全分配）**。2026 年 12 月 29 日，设备信任后个人签名 Increased 版成功启动。同一 iPhone 16 Pro Max、同为 `nominal`，Baseline 和 Increased 两轮安全 CPU 分配的采样物理峰值分别为 2,580.24 和 5,014.22 MiB。峰值时 XNU footprint 与系统报告余量合计为 3,376 和 6,144 MiB，是当时进程预算的估算。实际 Jetsam 终止阈值为 **Blocked**。原始回执见研究工作树的 `evidence/personal-increased-followup-yAC67c/REPORT.md`。
- 安全探测在下一步会侵占预留内存、系统发出内存警告或可用内存读数过低时结束。它给出已到达的 footprint 和安全停止区间。实际 Jetsam 终止阈值需要真机的系统事件。

按最接近 0、30、60、90、120 秒的采样点计算，四段平均吞吐为 11.71、7.14、6.63、6.65 次/秒。该曲线来自同一次已有热负载的 MatMul 探测，未采集 GPU 时钟、功耗或对照温度。见 原始累计迭代数 (`evidence/device-baseline-02/thermal.jsonl` in the research worktree)。

### Swift 单块复现

从工作树根目录按 [Swift package 的 fixture 步骤](../../../Hunyuan3DKit/README.md) 生成实际权重切片。用已签名的 Baseline App，在设备 Documents 下放置 `round2-block-fixture/input.safetensors` 和同目录两个权重文件。以 `--probe-block-parity` 启动，等待 `block_fixture_complete`，下载 `round2-block-fixture/swift-output.safetensors`。在本机将该输出与 `python-output.safetensors` 放在同一新目录，执行 `python Hunyuan3DKit/fixtures/parity.py compare <结果目录>`。设备探针保留已有的 Swift 输出，重复实验时先将旧输出另存，再在空的输出路径运行。

## Shape Only Alpha

用 [Alpha fixture](../../../Hunyuan3DKit/README.md#shape-only-alpha) 准备 RGBA 和固定参数。从 Baseline App 宿主写入以下实际文件。若使用 macOS 夹具准备目录，`bundle` 是指向本机权重的软链，传入设备时应复制完整的实体目录。

```text
Documents/shape-generate/
  foreground.png
  settings.json
  bundle/
    manifest.json
    shape-conditioner-dinov2l-float16.safetensors
    shape-dit-q8-blocks-only.safetensors
    shape-vae-decoder-float16.safetensors
```

在 iPhone 16 Pro Max 上以 Baseline 开发签名启动。从 `nominal` 状态在 App 内点 **Generate Shape GLB**，每次完成后立即点下一次，共三次并保持同一个前台进程。也可用 `--probe-shape-generate` 触发首轮。设备在块、查询或阶段边界检查前台状态、取消、384 MiB 内存余量和 `critical` 热状态。每次完成后在 `Documents/shape-runs/<RUN_ID>/` 写出 `receipt.json` 和 `telemetry.jsonl`，成功时有 `shape.glb`。

```sh
python "$probe/collect_device.py" --device-details "$DEVICE_DETAILS" \
  --evidence "$FRESH_EVIDENCE" --probe shape-generate --already-running --count 3
python Hunyuan3DKit/fixtures/shape_port.py summarize-alpha "$FRESH_EVIDENCE/shape-runs"
```

也可重复传入 `--run-id` 明确选择三轮。汇总器检查同一 PID、每轮 630 个块与 35,937 个查询点、核心时间 ≤900 s、阶段采样 XNU 峰值 ≤1,536 MiB 和释放记录。对每轮 GLB 使用 `shape_port.py check-glb`。切后台、按钮取消、缺失模型或损坏模型各用独立运行 ID，保留带有终态的回执并检查先前 GLB 哈希。破坏性输入只在独立的设备沙盒副本中构造。

**Verified（历史 PoC）**。iPhone 16 Pro Max Baseline 已签名运行 15 步、32 格、seed 42 的 robot Shape Only。用 `shape_port.py summarize-device JSONL SETTINGS` 检查 630 个块事件及末批 SDF query。端到端 820.54 s，XNU 阶段采样峰值 740.08 MiB。原始 JSONL 和 GLB 位于研究工作树的 `Hunyuan3DKit/fixtures/evidence/shape-only-01/`。

**Verified（四面体提取基线）**。候选 `8e8283c` 使用个人开发签名在 Baseline 模式完成连续三轮 robot 生成和四项停止／失败用例。计算资源、几何与数值结果见 [Shape Only Alpha 验收](../../../Hunyuan3DKit/README.md#iphone-16-pro-max-acceptance)。原始构建与签名回执、设备读取命令、JSONL 和 GLB 保存在研究工作树的 `evidence/shape-alpha-device-2_1lxlr0/`。其中 `continuous-final/` 包含通过汇总器的三份回执，`negatives-01/` 和 `corrupt-retry-02/` 包含四项用例及先前输出哈希复核，`packed-01/` 包含 q8 MoE 对照。

| 验收样本 | 运行 ID |
|---|---|
| robot 第 1 轮 | `33350EE5-E516-4B89-A2A1-A1D17F10F4E0` |
| robot 第 2 轮 | `FD957301-0EB4-493D-8A6E-B2F3836BB3F4` |
| robot 第 3 轮 | `BEC16B9D-E6B6-4A29-BCC5-C128BEFC64AF` |
| aloe 离线 | `9870FEFD-A58E-4C0C-8171-1672238B90D5` |
| 取消 | `93D8668B-6DA0-4324-9DC4-921F56DB43B2` |
| 切后台 | `DA8BF72D-BCCC-47A1-985D-312D14DB2D9A` |
| VAE 文件缺失 | `421923DF-0E96-4892-8656-EF16B5C8CAB8` |
| VAE 文件损坏 | `0CD420C4-FCED-4E69-8087-9130C887B07E` |

| SHA-256 项目 | 摘要 |
|---|---|
| 签名可执行文件 | `86d566ed937331becee4839c7ff01cf170aa6433568a7de946f8d56052c55970` |
| Bundle v2 清单 | `dced13af6fd98afe957cb18dc7413dc82babc285aec9c48ab1685cea2fc20a0c` |
| robot RGBA 输入 | `cede0305aedd950a6e4e0f217a9b17679317b58f840d5bbc40cbadda726d8302` |
| robot GLB | `063504f529e7690c5992a6b31a5eb7269efdb6b87b055f9a329978383fee7e68` |
| aloe RGBA 输入 | `59d6029196ffa018a1992ed989ab899dfe2a9162f4f52e123246216ae0de46da` |
| aloe GLB | `d489f6be8985f63f02b842c16ced3088458cefc8e6acc52eaea0de0031f6a1cc` |

**Verified（离线功能）**。飞行模式开启、Wi-Fi 和蜂窝关闭后，aloe 使用同一版本的本地 Bundle 生成水密 GLB。核心耗时 875.15 s，阶段采样 XNU 峰值 772.03 MiB，释放后的 MLX cache 为 0。输入和网络设置已回读恢复。原始回执在 `aloe-offline-01/`，网络状态回执在 `offline-device-ui/`。

四面体基线保留了主要叶片间隙，外伸细叶出现局部断点。对比图和几何 JSON 在 `aloe-offline-01/`。

**Verified（32 格面轮廓候选几何复验）**。同一 iPhone 上的 `51E1ECC8-2E74-4AB4-94F5-BFFA0C4EAF58` 恢复了外伸细叶的可见连续性并保留主要叶片间隙。签名回执与源码清单位于 `aloe-32-extractor-crosscheck-01/signature-preflight-01/` 和 `aloe-32-extractor-crosscheck-01/merge-candidate-1kgfctk4/`，四视角、近照、GLB 与逐阶段遥测位于 `aloe-32-extractor-crosscheck-01/device-32-01/`。

**Verified（32 格面轮廓候选离线复验）**。同一签名候选在飞行模式开启、Wi-Fi 和蜂窝关闭时完成 aloe，运行 ID 为 `86B868EB-2517-47B3-A703-38D1BB59D19A`。核心耗时 894.59 s，阶段采样 XNU 峰值 773.56 MiB，释放后 MLX cache 为 0。GLB SHA-256 为 `d3930684e60062b30ce5b42b471871ca7cb2345230715107ac125f6a812e0242`，与已评审版本一致。输入、网络与清单已回读恢复，七份既有 GLB 哈希一致。原始回执位于 `aloe-32-extractor-crosscheck-01/device-final-gates-02/offline-aloe/`。

**Verified（32 格面轮廓候选的停止与失败路径）**。四项终态回执里的二进制 SHA-256 均与 `signature-preflight-01/signing.json` 一致。每项清空 MLX cache 且无新 GLB。原始回执位于 `aloe-32-extractor-crosscheck-01/device-final-gates-02/`。

| 用例 | 运行 ID | 终态 |
|---|---|---|
| 取消 | `1043C213-A483-4E61-AF19-8B9B01802DB1` | `stopped / userCancelled` |
| 切后台 | `957ABA3F-1F95-4E82-9238-96D823D9D689` | `stopped / leftForeground` |
| 缺 VAE 文件 | `35CFD43E-0C29-4C9E-BFF7-EF72AC7F3CFB` | `failed`，校验阶段报告文件缺失 |
| VAE 文件损坏 | `1D5A6819-BFB8-4AD7-B575-E2978683D9F3` | `failed`，校验阶段报告 SHA-256 不符 |

**历史时延门槛未通过（首个 32 格面轮廓候选）**。采集器中断后接回首轮的原进程，完整回收两轮设备回执。第一轮核心耗时 881.33 s，第二轮 963.65 s。两份 GLB 均与已评审版本字节一致，独立检查通过。两轮均完成 630 个 DiT 块与 35,937 个查询，释放后 MLX cache 为 0，且未采到 `critical`。第二轮超出 900 s 门槛，第三轮未启动。已回读恢复网络、输入、配置和模型清单。原始回执与阶段分析在 `aloe-32-extractor-crosscheck-01/device-robots-03-resumed/`，原采集日志保存在 `device-robots-03/`。

### MoE 压缩候选的真机回执

**Verified（连续资源验收）**。最终候选 `bc8d78e` 的个人开发签包使用默认 Alpha 入口，不带实验启动开关。`MinimumOSVersion` 和 `LC_BUILD_VERSION minos` 均为 iOS 17.0，SDK 为 27.3，Baseline 签名不含 increased-memory-limit entitlement。以下运行发生于同一台 iPhone 16 Pro Max（iOS 27.3.1）。

| 用例 | 运行 ID | 终态 |
|---|---|---|
| q8 MoE 单块 | `CBDB948A-DB0D-465A-A7A2-E15D6C2D6C93` | 对 Python 的 NRMSE 为 0.001739 |
| robot 第 1 轮 | `993A2E92-5926-4ACA-B572-27EB21B2179D` | `success` |
| robot 第 2 轮 | `D54662F8-1DB6-4FEC-A370-957775B7D795` | `success` |
| robot 第 3 轮 | `B8C73B78-0C72-4396-9085-CFBE61D0379D` | `success` |
| aloe 离线 | `4F435325-CA32-44AE-AC47-FD14ED1C0154` | `success`，采样物理峰值 684.99 MiB |
| 取消 | `6AF0C866-5F92-4EDD-AF8F-3FB283707D89` | `stopped / userCancelled` |
| 切后台 | `0ED08B54-E02D-4E0C-BEA1-A14533451890` | `stopped / leftForeground` |
| 缺 VAE 文件 | `A55BDCFE-5E85-4161-A4F2-E01149C0F6B7` | `failed`，校验阶段报告文件缺失 |
| VAE 文件损坏 | `56E827BE-430E-4260-83E2-CA416B4BF1C2` | `failed`，校验阶段报告 SHA-256 不符 |

四项停止与失败用例均记录单次释放、清空 MLX cache，并保留先前 GLB。两次停止发生在 DiT 执行期间；模型负例在 conditioning 前终止。三轮资源与几何指标见 [Shape Only Alpha](../../../Hunyuan3DKit/README.md#compact-moe-alpha)。原始签包、设备命令回执、JSONL 和 GLB 位于研究工作树 `evidence/shape-alpha-device-2_1lxlr0/dit-latency-cfunpn/production/`。

离线 aloe 的核心耗时 585.21 s，含校验的总耗时 588.25 s。GLB 摘要与已评审版本 `d3930684e60062b30ce5b42b471871ca7cb2345230715107ac125f6a812e0242` 一致。网络、原始 RGBA、设置和模型清单已恢复，15 份历史 GLB 通过哈希回读。汇总位于 `production/acceptance-summary.json`，逐次原始证据位于 `production/iphone-device/`。
