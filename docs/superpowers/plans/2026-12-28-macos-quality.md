# macOS Quality Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付可显式开启的 macOS `--execution-policy quality`，以正常 CLI 的严格画质等价及资源回归结果独立合入。

**Verified**。2026 年 12 月 29 日已快进合入 macOS 本地 `main@761830d`。含 Torch/API/UI 的完整环境跑完 204 项（1 项跳过），专用 Torch-free 环境 49 项定向通过。见 [合入回执](../../../experiments/apple-mobile-runtime/round2-low-memory/results/quality-merge-Ht2lOK/REPORT.md)。

**Architecture:** 从本地 `main` 的 `54f20ee` 创建独立候选 worktree，仅移入 Round 2 的 Quality 补丁。保持既有 launcher 和 Python Pipeline 默认契约。实验侧在进程内调用同一正常 MLX runner，仅采样和检查产物。

**Tech Stack:** Python 3.11.16、MLX 0.32.4、现有原生图像及网格扩展、Darwin arm64 live XNU `phys_footprint`。

**Spec:** [Apple Runtime · macOS Quality 与 Shape Only Alpha](../specs/2026-12-28-apple-runtime-production-design.md)

## Global Constraints

- `default` 保留完整 Reference UNet、原有 VAE encode、decode chunk 2 和批量 CFG。`quality` 启用 lean FP32 Reference UNet 与确定性 VAE encode/decode chunk 1，保留批量 CFG、模型精度、Shape 与 Paint 参数。
- Torch-free 审计、Gradio、Torch、非 Apple Silicon 路径和已有 Python 调用方式保持兼容。权重从原有 `artifacts` 只读使用。
- 三图固定 Shape 30 步、Paint 15 步、Shape seed 42、Paint seed 0、octree 256、40,000 面、烘焙 2048²、渲染 1024²。报告以同机同权重的正常 CLI 为准。
- 所有 GPU 生成串行经过现有 `run_checked.py`。原始结果留在实验工作树。主线候选仅含 Quality 代码、相关测试、README 和验收摘要。本地完成后按用户授权范围处理远端。

## Review Focus

- 省略 `--execution-policy` 以及 `default` 的现有产物与 `54f20ee` 一致。任务 1、3。
- 随机或外部噪声的 VAE 既有调用保持批处理。任务 1。
- 精简模型遇到缺失、额外或形状不匹配的 reference 权重会失败。任务 1。
- 只有 GLB 相同而任意 Paint 视图或预览变化时，验收结果为失败。任务 2。
- Guard 拦截、未结束或串错 checkout 的回执无法被计入 ABBA。任务 2。

## 文件职责

| 路径 | 职责 |
|---|---|
| `tools/quality_demo/run_mlx_end_to_end.py` | CLI 开关、构造参数和新增 `config.execution_policy` 报告字段 |
| `hy3dpaint/mlx_paint_pipeline.py`、`mlx_paint_vae.py`、`mlx_unet.py`、`mlx_weight_bundle.py` | VAE 分块、lean reference 构造与严格加载 |
| `tests/test_launchers.py`、`test_mlx_paint_vae.py`、`test_mlx_weight_bundle.py` | CLI、编码和权重契约回归 |
| `experiments/apple-mobile-runtime/round2-low-memory/{run_quality_cli.py,compare.py,summarize_abba.py}` | 正常入口采样、严格比较与 ABBA 汇总。仅维护在实验工作树 |
| `experiments/apple-mobile-runtime/round2-low-memory/test_quality_cli_acceptance.py` | 不加载权重的验收脚本回归 |
| `README.md`、`docs/macos-quality-validation.md` | 用户用法和发布候选验收摘要 |

计划预检在当前实验 worktree 通过 46 项 Torch-free CPU 检查及 3 项 CFG 检查。任务 1 在独立候选提交上复跑。见[预检日志](../../../experiments/apple-mobile-runtime/round2-low-memory/results/quality-plan-preflight-s1Evyf/)。

### Task 1: 固定候选代码与默认语义

**接口**。沿用 `MLXPaintPipeline(..., vae_encode_chunk_size=0, vae_decode_chunk_size=2, lean_reference_unet=False)`、`PaintVAEEncoder.encode(..., chunk_size=0)`、`load_reference_model_weights(..., strict=False)`。CLI 输出 `config.execution_policy`，值为 `default` 或 `quality`。旧报告缺少该字段时按 `default` 读取。

- [x] 在实验 worktree 导出相对 `54f20ee` 的七文件补丁并记录 SHA-256。将干净的 `54f20ee` checkout 作为基线，另建 `feat/macos-mlx-quality` worktree 导入补丁。用 `git apply --check` 核对，再执行 `git apply`。为两个 checkout 准备 ABI 相同的原生扩展和同一外部 Torch-free 解释器，固定 `HUNYUAN3D_ARTIFACTS_ROOT` 指向同一个真实路径。
- [x] 检查现有回归。仅在缺覆盖时补上断言。`test_default_policy_parity` 对省略和显式 `default` 核对参数映射分别同为 `(0, 2, False)`，对 `quality` 核对 `(1, 1, True)`，CFG 路径保持一致。`test_vae_sampling_unchunked` 在固定显式噪声下检查默认 encode 数值及调用次数。`test_reference_bundle_strict_validation` 分别检查缺键、额外键、同名错误 shape 被拒绝；用实际 bundle 记录匹配的 686 个键和形状。把旧报告读入正常的摘要读取方，确认允许新增字段。
- [x] 使用候选 worktree 的 `PYTHONPATH=tools/quality_demo:tests`，运行 `rtk proxy "$CLEAN_PYTHON" -m unittest -v test_launchers test_mlx_entrypoint test_mlx_paint_vae test_mlx_weight_bundle test_r7_runtime_audit`，另用 `rtk proxy "$TORCH_PYTHON" -m unittest -v test_mlx_cfg` 对照三分支公式。前者的禁用包与已导入模块列表须为空。保存 CPU 日志及权重回执。
- [x] 用 `HUNYUAN3D_MLX_PYTHON="$CLEAN_PYTHON"` 从公开 `cli --help` 检查正常参数转发。只提交七个候选 Python／测试文件和新增的必要回归。记录候选完整 SHA。

### Task 2: 可复跑的采样与验收检查

**接口**。保留 `run_quality_cli.py --checkout-root CHECKOUT --output-dir FRESH_DIR [--execution-policy default|quality] --image IMAGE`。为 `summarize_abba.py RESULT_DIR` 增加 `--production-cli`，读取 `1-baseline`、`2-quality`、`3-quality`、`4-baseline` 四个标签，输出 `footprint_reduction_percent`、`wall_change_percent` 和 `passed`。原来的实验模式仍可读取原有 `quality-chunked` 结果。

- [x] 以小型 JSONL 和临时产物编写验收脚本回归。运行证据缺完成标记、返回 count 非 93、少一次成功 guard、进程重复、实际策略与槽位不同、参数/前景/权重哈希不同、同名 Paint PNG 像素或文件变化时拒绝。边界样例覆盖降峰恰好 15%、耗时增幅恰好 5% 和任一超限。
- [x] 在既有 `compare.py` 的正常 CLI 分支额外对照 `paint_views/generated_0.png` 至 `generated_11.png` 的实际文件哈希、两种 GLB 纹理及四视角像素，任一组缺失或不同则严格验证失败。将 `default` 与 `quality` 的 `execution_policy` 字段单独核对，随后比较其余配置。基线对候选 `default` 的比较接受旧报告省略字段。
- [x] 复用 `Telemetry` 的 Darwin 布局（offset 144、size 372、count 93）与约 50 ms 周期。每次运行在 `checkout-root` 下启动并在导入前确认工作树来源，存 argv、基线或候选 SHA、输入/前景/模型哈希和 guard 回执。汇总以每次的 XNU 样本最大值计算两组均值。耗时取既有 `report.json.total_wall_s`。拒绝不完整结果并保留失败证据。
- [x] 以原始 robot 正常 CLI 回执校验 `compare.py --candidate quality`，以原始实验 ABBA 校验不带 `--production-cli` 的读法。所有派生结果写入新目录。测试验收脚本，日志与脚本变更保存在实验 worktree。

### Task 3: 正常 CLI 矩阵与独立合入验收

**接口**。以 `run_quality_cli.py` 的正常 runner 产出 `/results/<run-id>/<case>/<slot>/report.json`、同槽的 `*.telemetry.jsonl`、`*-tryN.run.json`、配对 JSON、四视角与 footprint PNG。ABBA 只有成功运行齐备时可计算合入结论。

- [x] 固定三张输入的 SHA-256。robot 用 `assets/example_images/Camera_1040g34o31hmm0kqa42405np612cg9dc6aqccf38.png`，coffee 用已保存的 `productization/inputs/coffee.png`，aloe 用 `assets/test_inputs/aloe_plant.png`。记录真实权重 SHA-256 及运行环境。利用正常配对回执之前，核对候选代码、全部输入、依赖及计时口径。
- [x] 用相同 Torch-free Python 在独立基线 checkout 运行 `54f20ee` 的 robot，省略策略参数。用候选 checkout 依序跑 robot 的 `default → quality → quality → default`。首轮显式传 `default`，末轮省略参数，确认报告均归为 `default`。各轮独立进程。用 ABBA 的前两轮作为 robot 画质配对，再跑 coffee 和 aloe 的候选 `default`／`quality` 两组。所有运行用外部 guard 串行守护。

  每次运行用新 `TAG`，其中 `GUARD` 指向 `hy3d-upgrade-evidence/20261208/run_checked.py`，`RUNNER` 指向实验工作树的 `run_quality_cli.py`。下面是 `quality` 槽位命令，其他槽位按上一步传参。

  ```sh
  rtk proxy "$CLEAN_PYTHON" -u "$GUARD" "$TAG" env \
    HUNYUAN3D_ARTIFACTS_ROOT="$ARTIFACTS_ROOT" \
    "$CLEAN_PYTHON" -u "$RUNNER" --checkout-root "$CHECKOUT" \
    --image "$IMAGE" --output-dir "$RUN_OUTPUT" --execution-policy quality
  ```

- [x] 校验基线 robot 与候选 `default` 的 GLB、12 张 Paint 结果、嵌入 PBR 和四视角一致。候选三组 `default`／`quality` 均通过同样检查。核对 ABBA `passed` 为真，XNU 均值降峰≥15%、端到端耗时均值增幅≤5%。质量或资源门槛失败时保留回执，修复后仅重测受影响的证据组。
- [x] 在 `README.md` 补充 opt-in 命令与 `default` 恢复方式。在 `docs/macos-quality-validation.md` 填入三图逐对结果、ABBA、可复跑命令、候选与基线 SHA、输入与权重摘要、CPU 回归及原始证据路径。执行 `git diff --check`，核对候选分支文件清单和依赖，形成可独立合入及回退的本地候选。

**验收记录。** 受控复测 robot ABBA 的物理峰值均值下降 27.10%，从 17.20 降至 12.54 GiB。端到端均值从 174.66 降至 172.23 s。三图默认与 Quality、原始默认与候选省略策略的 robot 全部严格等价，四组对照均核对 12 项模型资产摘要。首轮 robot ABBA 降峰 23.93%，耗时增加 7.18%，保留时延失败和 coffee 依赖错误的原始回执。隔离标准测试发现后，49 项定向检查、3 项 Torch CFG 对照和 7 项验收脚本回归通过。本地候选 `76b2b71` 的生产代码与测量提交 `71db301` 相同。48 GiB 为实测，其他容量为 **Estimated**。见 [首轮记录](../../../experiments/apple-mobile-runtime/round2-low-memory/results/quality-release-9394D5/) 和 [复测结果](../../../experiments/apple-mobile-runtime/round2-low-memory/results/quality-release-9394D5/retry-vision-01/post-matrix-02/)。
