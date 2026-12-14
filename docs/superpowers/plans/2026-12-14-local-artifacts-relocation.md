# 设计：把 hunyuan3d-artifacts 迁入工程目录并统一路径解析

- 日期：2026-12-14
- 状态：已实施完成（2026-12-14）。经 brainstorm，并经 Codex 审查（审查结论：方案可行，需补导入兼容与迁移验收；均已纳入）
- 相关计划：`2026-12-09-macos-hybrid-foreground.md`

## 背景与目标

模型产物目前位于工程外的 `~/Github/hunyuan3d-artifacts`（约 28G）：

- `Hunyuan3D-2.1-modelscope/`（11G，官方权重）
- `dinov2-giant/`（4.2G）
- `mlx-bundles/`（12G，离线转换产物）
- `rembg/`（172M，u2net 权重）

用户目标：**产物不进 git 追踪，但必须位于工程目录内**，避免出现"磁盘上工程外凭空多出一个目录"。`hy3d-upgrade-evidence`（约 17G）保持原位不动——它只是历史验证证据，用户决定不搬。

约束：磁盘仅剩约 47Gi，无法复制 28G；迁移必须是同卷 `mv`。

## 设计决策

### 1. 目录布局与忽略规则

- 工程根新建 `artifacts/`，沿用现有四个子目录名，所有脚本里的相对子路径不变。
- `.gitignore` 增加 `/artifacts/`（锚定仓库根，只忽略该目录；路径代码本身仍受追踪）。
- 不新建独立路径模块，常量放进已有的 `tools/quality_demo/mlx_runtime_paths.py`：
  - `REPO_ROOT = Path(__file__).resolve().parents[2]`
  - `DEFAULT_ARTIFACTS_ROOT = REPO_ROOT / "artifacts"`
- 保留 `HUNYUAN3D_ARTIFACTS_ROOT` / `HUNYUAN3D_MLX_BUNDLES` 环境变量覆盖语义。
- `hy3dpaint/mlx_utils.py` 在另一包目录，不跨包 import；就地按 `Path(__file__).resolve().parents[1]` 算根，但同时读取 `HUNYUAN3D_ARTIFACTS_ROOT`，保证覆盖语义与共享模块一致。

### 2. 代码改造清单（活跃代码）

路径解析核心：

- `tools/quality_demo/mlx_runtime_paths.py:14` — `DEFAULT_ARTIFACTS_ROOT` 改为基于 `REPO_ROOT`，保留环境变量覆盖。

硬编码绝对路径（改为引用共享常量，保留各自 CLI override）：

- `tools/quality_demo/run_shape_quality.py:14`
- `tools/quality_demo/run_paint.py:18,68`
- `tools/quality_demo/audit_mps.py:265`
- `tools/quality_demo/probe_fixed_conditions.py:885,887`
- `tools/quality_demo/probe_dino_parity.py:35`
- `tools/quality_demo/probe_dino_embeddings.py:53`
- `tools/quality_demo/probe_torch_aux_trace.py:23`
- `tools/quality_demo/trace_mlx_reference_up2.py:279`
- `hy3dpaint/mlx_utils.py:858-859` — 就地算 + 读环境变量

间接继承（改默认根后自动生效，纳入验证，无需改代码）：

- `tools/quality_demo/mlx_foreground.py:232` — rembg 路径由 `DEFAULT_ARTIFACTS_ROOT` 推导，`U2NET_HOME` 可覆盖
- `tools/setup_mlx_runtime.py:223,240` — `--artifact-root` 默认值与 foreground home

**不改**：

- `tools/quality_demo/capture_occluded512_local_layers.py:29`、`validate_r6_mlx_render_bake.py:304` — 指向 `hy3d-upgrade-evidence`，留在外部
- `mlx-bundles/{paint,shape}/*.json` 中的 `config_path` / `source_checkpoint` / `config` — 核实为**溯源字段**，运行时只读 SHA256（`source_sha256` / `config_sha256`），不打开这些路径，mv 后 bundle 仍可用

### 3. 导入兼容（Codex 审查要求）

这些脚本有三种入口：直接执行 `uv run python tools/quality_demo/xxx.py`、以 `tools.quality_demo.xxx` 导入、以及 `importlib.util.spec_from_file_location` 按文件路径加载（见 `test_paint_isolation.py` / `test_audit_entry.py`）。单一 import 写法无法覆盖全部。

- 实施中发现：单纯 `try/except` + 裸导入在 `spec_from_file_location` 入口下失败（脚本目录不在 `sys.path`，`ModuleNotFoundError`）。最终采用：包上下文用相对导入 `from .mlx_runtime_paths import ...`；`except ImportError` 时用 `importlib.util.spec_from_file_location` 从 `Path(__file__).resolve().parent / "mlx_runtime_paths.py"` 按文件路径加载，完全不依赖 `sys.path` 或包上下文。
- `hy3dpaint/mlx_utils.py` 因跨包，就地算根并读取 `HUNYUAN3D_ARTIFACTS_ROOT` 环境变量，保持覆盖语义一致。
- 已用三种入口实测通过：包导入、直接执行 `run_paint.py --help`、`python -m unittest tests.test_paint_isolation tests.test_audit_entry`（9 项通过）。

### 4. 文档

更新活跃文档中的下载/路径说明：

- `README.md:70-78`
- `docs/mlx-torch-free-runtime.md:21,57,98-100`
- `docs/mlx-productization-plan.md`
- `docs/handoffs/2026-shape-demos/RESTORE-local-artifacts.md`

`docs/handoffs/` 下约 70 篇历史实验记录**不改**——它们记录当时的真实路径，改动反而失真；在本设计文档统一说明。

### 5. 测试

- `tests/test_mlx_runtime_paths.py` 全用环境变量注入，不受默认值改动影响。
- 新增断言：不设环境变量时，默认根解析为 `ROOT / "artifacts"`。

### 6. 数据迁移步骤

执行前检查：

- shell 配置未设置 `HUNYUAN3D_ARTIFACTS_ROOT`、`HUNYUAN3D_MLX_BUNDLES`、`U2NET_HOME`、`HY3DGEN_MODELS`、`HUNYUAN_PAINT_UNET_CKPT`（已确认）
- 无进程占用模型文件（已确认）
- 目标 `artifacts/` 不存在（已确认）
- 源目录内无软链（已确认，同卷）

迁移（一步到位，**不要**先建空 `artifacts/` 再整体 mv，否则会多嵌套一层）：

```bash
mv /Users/daubert/Github/hunyuan3d-artifacts \
   /Users/daubert/Github/Hunyuan3D-2.1-macOS/artifacts
```

迁移后：

- `git status --short` 工作树干净
- `git check-ignore -v artifacts/` 确认忽略生效
- `git ls-files artifacts/` 为空，确认未被追踪
- 无环境变量时，`resolve_model_paths` 能解析到工程内 `artifacts/` 且所有必需 safetensors/配置文件存在

### 7. 验证

1. 单元测试：`test_mlx_runtime_paths.py` 全通过 + 新增默认根断言；再跑 `test_python_layout.py`、`test_audit_entry.py`、`test_paint_isolation.py`。
2. 静态检查：活跃代码 grep 不到旧绝对路径（历史 handoff 除外）。
3. 真实解析：用 mlx 环境跑 `resolve_model_paths`，不带环境变量，确认指向工程内 `artifacts/` 且必需文件齐全；三个独立进程分别验证三种 import 入口。
4. 端到端生成可选（约 3 分钟且占 GPU），至少验证 `--help` 与 preflight 不报错。

### 8. 回滚

`mv` 可逆（同卷、瞬间、无数据损失）；代码改动在提交前可丢弃。迁移前确认 `artifacts/` 未被 `git add`（当前工作树干净，不存在此问题）。

## 验收标准

- `~/Github/hunyuan3d-artifacts` 不再存在，产物全部位于工程内 `artifacts/`。
- `artifacts/` 被 git 忽略且未被追踪；`git status` 干净。
- 所有测试通过，三种脚本入口都能解析到工程内默认根。
- `hy3d-upgrade-evidence` 位置不变。
