# 设计：macOS 默认 MLX 与显式 Torch 运行环境

- 日期：2026-12-14
- 状态：本地实现完成，待审阅

## 目标

仅 Apple Silicon macOS 的 `cli` 与 `app` 在未指定后端时默认运行 standalone MLX。显式选择 `--backend torch` 时，首次自动建立 `.venv-torch-runtime`，后续复用该环境。Windows x86_64 与 Linux x86_64 保持 Torch/CUDA 默认路径。MLX 默认仅适用于 Apple Silicon macOS。

## 方案比较

### A. 一个 venv 根据后端反复切组

复用 `.venv`，通过精确 `uv sync` 在 MLX 与 Torch 组之间切换。该方案减少一个环境目录，但切换会删除另一组依赖，需要恢复对应的原生扩展，也不能在两个后端间并行运行。

### B. 两个 venv，macOS 默认指向 MLX

`.venv` 只同步 MLX 运行组。Torch 仅在显式选择时创建或同步到 `.venv-torch-runtime`。入口按平台选择默认后端。保留依赖隔离与并行运行能力，增加一个明确的 Torch setup 入口。

### C. 保留当前默认和环境目录

继续以 Torch/MPS 为默认，仅更新文档。此方案不符合 macOS 默认运行 MLX 的目标。

采用方案 B。`pyproject.toml` 的 `default-groups = ["torch"]` 是项目级静态设置，不能为各操作系统分别声明默认组。保留它以保持 Linux x86_64/Windows x86_64 的常规 Torch 环境；Apple Silicon macOS 的 MLX setup 显式同步 `mlx-runtime` 组，使用 `uv run --no-sync` 启动，避免补装 Torch 默认组。

## 设计与实现

- 仅 Apple Silicon macOS 未指定后端时，launcher 转发到 MLX runner。Windows x86_64 与 Linux x86_64 未指定后端时保持原 Torch/CUDA 路径。Intel macOS 不是当前 uv 锁文件声明的目标。
- `--backend torch` 在 macOS 选择 `.venv-torch-runtime`。环境不存在时自动调用 Torch setup，再用该解释器执行原入口。
- MLX setup 默认目标改为 `.venv`，精确同步 `mlx-runtime` 及显式可选组。同步前允许旧 Torch 包存在，同步后继续执行严格 Torch 污染检查。
- MLX launcher 默认解释器改为 `.venv/bin/python`，保留显式环境和解释器覆盖参数。
- 新增 Torch setup，创建 `.venv-torch-runtime`，显式同步 `torch` 组及可选 UI 或 API，安装并验证 editable rasterizer，并校验共享 mesh inpaint 扩展。
- 不更改 Windows setup 文档、默认依赖组或默认 launcher 分支。

## 验收与回滚

- 单元测试覆盖 Apple Silicon macOS 默认转发到 MLX、显式 Torch 选择及首次 setup、MLX 精确同步、Torch setup 组选择，以及 Windows/Linux x86_64 默认 Torch 路径。
- CLI 与 Gradio 的 `--help`、setup 脚本参数解析和 diff 检查通过。
- 设备验证仍需在对应环境实际完成一次 MLX 和 Torch smoke run。本地实现阶段不安装或重建两个 venv，也不执行模型推理。
- 回滚时恢复 launcher 和 setup 默认路径，移除 Torch setup 脚本与环境忽略项，再恢复 README 和 runtime guide。现有 `.venv`、`.venv-mlx-runtime` 与模型 artifacts 不需要删除。
