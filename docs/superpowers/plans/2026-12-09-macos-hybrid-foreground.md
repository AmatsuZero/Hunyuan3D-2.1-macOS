# macOS Hybrid Foreground Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** macOS 混合 CLI/Gradio 默认用系统 Vision；安装兼容组后可选 rembg。旧能力与交付物对照不过，不切默认值。

**Architecture:** 共用一份现有 Vision 算子；混合层单独负责选择引擎、处理 alpha、保留旧 Paint 输入约定。引擎随每次 UI 请求传递。先在隔离候选接好两个入口，再调整依赖，最后用真实安装与生成验收。

**Tech Stack:** Python 3.11、uv、Pillow、PyObjC Vision、Torch/MPS、Gradio；独立 MLX/Metal 为单独的回归对象。

**Spec:** [已确认的设计](../specs/2026-12-09-macos-hybrid-foreground-design.md)

## Global Constraints

- 默认 Vision 范围：Apple Silicon macOS 14+；无自动回退、无自动装包。模型缓存、老 venv、原生扩展和历史 GLB 只读。禁止用已混装的环境证明干净安装。
- 混合兼容组保留 rembg 2.0.65 / onnxruntime 1.16.3；独立 MLX 兼容组保留 2.0.59 / 1.20.1。默认混合仍用 Torch/MPS；独立仍须显式启用；不删混合 Paint 的 OpenCV。
- GPU 和生成测试只经原始 `run_checked.py` 与 `.gpu.lock` 串行。守卫 busy 就停止，不排除进程。报告候选检出目录、提交、解释器、输入/模型哈希、引擎、设备与实际结果。
- [既有算子门槛](../../mlx-productization-plan.md)：cache NRMSE ≤0.01、write ≤0.03、每步 latent ≤0.01、PNG 均差 ≤0.25/255 且峰值 ≤32/255。不同分割器不要求像素相同；不能用跨引擎的“看起来差不多”放行同引擎回归。
- 任务提交先留在候选工作树。任何既有用例消失、新增跳过、旧输出不符、无贴图、自动回退或不可复查的质量下降，都阻止产品变更合入 main。

## Review Focus

1. 已抠好的机器人跳过分割时，Paint 仍拿到刚刚给 Shape 的 RGBA；旧 rembg CLI 仍按原路径读图（任务 2）。
2. 全不透明 RGBA、带 EXIF 方向、全透明、无主体分别有明确结果；系统或可选包不可用时不能发起下载或换引擎（任务 1、2）。
3. Gradio 勾选“重新抠图”与选择引擎互不覆盖；两个按钮、多个会话、非空多视图均不串用参数（任务 3）。
4. 即使不安装 ONNX，旧模块仍可导入，打开 UI 时也不加载分割器。兼容组必须能执行真实推理，不能仅凭包名判断（任务 1、4、5）。
5. Gradio 启动代码会捕获 Paint 的初始化异常：返回 HTTP 200 可能只剩 Shape。必须从真实请求取回带材质的 GLB（任务 5）。

---

## 实施前的对照

基线代码 `6b8d76d`；设计提交只涉及文档。已在该代码重跑宿主 168 项、独立 76 项，各跳过 1 项。逐项保存旧 rembg 与独立 Vision 的机器人、芦荟、咖啡 RGBA/alpha 哈希（同机、同输入，不走网络）；独立机器人 CLI 与咖啡 Gradio 的归档各 19 个文件已重新核验。收据：本机 `~/Github/hy3d-upgrade-evidence/20261209/hybrid-vision-design-4jZ8pd/plan-baseline.json`。这些是**改前**结果，不是候选验收。外部证据不可用时，要从该提交和同一套输入重建，不能从候选自己生成期望值。

后文以 `checked TAG COMMAND…` 表示本机已有的预检：在候选工作树根目录用 `python3 "$GUARD" "$TAG" env PYTHONDONTWRITEBYTECODE=1 COMMAND…`，`GUARD` 指向原始守卫、每次 TAG 唯一。`$PY` 为测试用 Python 3.11。实际 uv/CLI/UI 验收须使用从**候选 checkout**安装的临时环境，并断言 launcher 的 checkout 与 native 库归属；不能误跑主仓的 editable 安装。

### Task 1：隔离引擎加载，共用现有 Vision 算子

**Files:** 新建 `hunyuan3d_launcher/vision_foreground.py`、`hunyuan3d_launcher/hybrid_foreground.py`、`tests/test_hybrid_foreground.py`；修改 `tools/quality_demo/mlx_foreground.py` 与 `hy3dshape/hy3dshape/rembg.py`。保留现有独立测试的导入与可注入入口。

**Interfaces:** `prepare_hybrid_foreground(image, *, engine="auto", force=False) -> tuple[Image.Image, dict]`；诊断含 `requested_engine`、`actual_engine`（保留 alpha 时为 None）、`action`。旧 `BackgroundRemover()` 的构造和调用签名不变。

- [ ] 写失败用例：半透明 RGBA 用 auto 时 `out.tobytes() == image.tobytes()`、`actual_engine is None` 且两个分割器调用次数为 0；全不透明 RGBA 走提取，强制重算只调用所选引擎一次；全透明报错。覆盖 EXIF 旋转、旧系统、无主体、Vision 出错不回退及缺 rembg 时的安装提示。
- [ ] 运行 `checked TAG "$PY" -m unittest discover -s tests -p test_hybrid_foreground.py -v`；确认因缺少接口或行为不符而失败。把可测试的环境解析与实际推理分开。
- [ ] 将原有 Vision 像素缓冲区读取与请求原样提取，共享模块只在真正需要时加载 PyObjC；独立层保留原签名、报告、`auto/always/never` 和 U2NET 选项。兼容保留可能没有 editable launcher 的旧独立解释器直接运行脚本的能力。从旧 checkout 移出的逻辑不复制第二份。
- [ ] 旧混合 rembg 保留 `new_session()` 与 `bgcolor=[255,255,255,0]`，首次使用才导入/建 session。确认导入旧类无需 ONNX，显式请求缺包时尽早失败；勿共用独立版不同参数的 rembg 实现。用禁止导入 Torch/MLX/Gradio 的新进程测试共享 Vision 模块。
- [ ] 新用例与 `test_mlx_foreground.py` 通过；按改前输入重放两种引擎，三个样本分别与**相同引擎**的 RGBA、alpha 哈希精确匹配，再提交本任务。独立的 direct-script、旧 API/示例导入各自做 smoke，不执行训练。

### Task 2：接入混合 CLI，保持旧 Paint 输入约定

**Files:** `hunyuan3d_launcher/launcher.py`、`demo.py`、`tests/test_launchers.py`。**Interfaces:** 两个混合 parser 接受 `--foreground-engine auto|vision|rembg`（默认 auto）；CLI 使用任务 1 的结果；独立 `--backend mlx-standalone` 仍在混合 parser 前分发。

- [ ] 写调用边界测试：`self.assertIs(shape_input, paint_input)` 同时覆盖 Mac auto 的提取和保留 alpha；显式 rembg 和非 Mac auto 时 `self.assertEqual(paint_input, original_path)`。覆盖 `--no-texture`、缺包在加载 3D 权重前拒绝、保留既有 `--help`、独立参数转发。
- [ ] 运行 `checked TAG "$PY" -m unittest discover -s tests -p test_launchers.py -v`，核实新增断言先失败。接入 engine 后再跑同一组，记录实际引擎/动作（CLI 输出一条可读诊断）；保留旧引擎对老格式与透明度的既有取图约定。提交。

### Task 3：Gradio 按请求选择，不留全局引擎状态

**Files:** `gradio_app.py`、`hunyuan3d_launcher/hybrid_foreground.py`、`tests/test_hybrid_gradio_foreground.py`。**Interfaces:** 为 `_gen_shape`、`shape_generation`、`generation_all` 在现有参数末尾增加 `foreground_engine="auto"`；服务器启动选项仅决定该控件的初始值。

- [ ] 写失败用例：同一进程交错提交 Vision/rembg 并分别记录请求与实用引擎；两个按钮都把选项传至对应回调；同一次多视图请求的所有非空视图收到同一个选项。无 ONNX 时不显示 rembg，无 ONNX/无权重时 UI 启动不能创建 session。
- [ ] 运行 `checked TAG "$PY" -m unittest discover -s tests -p test_hybrid_gradio_foreground.py -v`，确认失败。删掉启动即建 `rmbg_worker` 的依赖；请求中显式传 engine、force，沿用已有 stats 字段并追加前景诊断。Mac 默认为不强制覆盖 alpha；非 Mac 保留旧勾选和取图语义。禁用/伪造的选项要报错。
- [ ] 重跑 UI 用例及 launcher 回归；按两种提交次序检查结果，启动/请求不改其他会话的选择。测试发现器须实际运行新增用例。提交。

### Task 4：调整 uv 组，用真实安装证明没有删错依赖

**Files:** `pyproject.toml`、`uv.lock`、`tests/test_project_layout.py`、`README.md`、`docs/mlx-torch-free-runtime.md`。**Interfaces:** 新增混合组 `hybrid-foreground-onnx`，独立 `foreground-onnx` 的名称、版本及安装命令不变。

- [ ] 写失败用例：macOS `shape/torch` 包含 Vision 桥且缺少 rembg/onnxruntime；Win x64 `shape/torch/foreground` 保留旧包；分别断言两个 macOS 兼容组的版本、组间冲突与禁止错误组合。先运行 `"$PY" -m unittest discover -s tests -p test_project_layout.py -v` 看见旧 manifest 的失败。
- [ ] 复用现有 foreground 组的平台标记，保留原 CUDA pip 清单；仅为不兼容包声明必要组冲突。执行 `uv lock`、`uv lock --check`，查看锁中意外的版本变化；无因果关系的升级不随带。
- [ ] 在不同的**空环境**分别 `uv sync --locked`：默认、默认 + ui、默认 + ui + hybrid-foreground-onnx。完成实际原生扩展初始化；用包元数据、`find_spec`、`uv pip check` 验证安装，用单独的空分割缓存证明默认 UI/生成没有下载分割模型。保留干净环境运行 Gradio 的证据。单独校验 Shape-only、独立 MLX 默认与 ONNX 安装计划、Windows 锁解析；不把解析声称为 Windows/CUDA 实机验证。
- [ ] 在独立 MLX 的 ONNX 兼容环境，使用缓存和真实 `--foreground-model u2net`、`u2netp` 各对咖啡图做前景推理；逐项对照同版本改前的模型哈希、CPU provider、RGBA 与 alpha，并验证没有 Torch。更新 README 的安装与启动例子、已有 editable rasterizer 的 `--inexact` 注意事项及旧系统提示；重跑 layout 和安装矩阵后提交，仍不切换主干。

### Task 5：真实生成、对照和合入决定

**Files:** 更新 `docs/mlx-productization-plan.md` 的验收证据；本机核验脚本、逐文件清单和图片留在独立证据目录。**Interfaces:** 消费前三个任务提供的入口、任务 4 的环境，以及改前的输入/输出签名；不更改产品接口或放宽测试。

- [ ] **基准对齐。** 从未改的 hybrid checkout 采集或复验旧 CLI 与 Gradio 的实际 Shape、Paint/GLB 和材质结果；相同模型、seed、输入、精度、阶段参数。固定随机性须作用在真实推理进程（混合 CLI 目前没有公开 seed 参数）；不能把历史 pure Torch/MPS、关闭抠图的对照当作旧 hybrid rembg。必要时在只供比较的入口固定随机源，另跑真实生产入口。
- [ ] **独立 MLX 不退化。** 在候选 checkout 的独立环境重跑历史设置下的机器人 CLI 与不透明咖啡 Gradio 队列。每例将前景、Shape、12 张 Paint 视图、3 张 JPEG、四视图及完整 GLB 分别匹配归档。完整 GLB 的 SHA-256 应分别为 `cb0b4324bf88a3aeea01c8573c0c4a0e324ce0285879e5261026fa6f5abb4932` 和 `c7c5f6b16fd93e6312439457d5753930aeab9d061f60365f02a54a9fb668fc9e`。核对 GPU、禁用包及链接审计；若机器或系统不同，须先在该机运行提交前参考，不能更新期望值来消除失败。
- [ ] **混合新旧能力。** 三图串行生成；旧兼容引擎与改前同模式比较：前景逐像素一致，核对拓扑、嵌入 PBR 材质和四视图。相同基准若可复现则匹配内容；动态计时/路径元数据单独比，不忽略几何或纹理。若未改基准自身不可重复，先记录重复测量和原因，不放宽阈值。新 Vision 的 alpha 与独立 Vision 精确比；芦荟和咖啡做两引擎并排对照。另用相同 Paint 取图策略隔离分割差异。标出叶尖、杯柄孔和背景，报告网格、四视图、耗时/峰值内存。无主体/明显退化或无法判定时暂停默认切换，提交对照审看。
- [ ] **真实入口和失败情形。** 默认 CLI 跑 Shape-only 及纹理生成。无 ONNX UI 实际上传并取回带材质 GLB；同一个带兼容组 UI 服务中交替提交两引擎，验证 Shape-only 和 Shape + Paint 两个按钮，检查结果可打开且有期望的 PBR 贴图。制造无主体/缺依赖的请求，确认不会返回假成功或换引擎。关服务后验证端口释放。另在既有 Torch API 环境验证旧 worker 的导入与 rembg 调用；CUDA/Windows 如无实机明确记录限制。
- [ ] **最终回归与回退。** 分别从候选执行完整宿主 suite 与独立 MLX suite，并实际发现本次新增的适用用例。和改前的测试 ID 与 skip 原因逐项比，不只数绿灯；原生库与历史模型资产不改写。所有必需证据齐备后提交报告、快进 main、推送并回读远端、更新原交接；未通过只保留候选和证据，不修改默认安装。若合入后确认退化，用反向提交成组恢复运行时、清单及锁，复跑上述能力检查，不重写 Git 历史、删除模型或清理用户 venv。
