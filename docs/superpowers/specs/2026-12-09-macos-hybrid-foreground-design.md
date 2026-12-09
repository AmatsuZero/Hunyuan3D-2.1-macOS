# macOS 混合后端：默认 Vision 抠图，按需启用 rembg

设计基线：`6b8d76d`。设计已确认；以下是验收后才可发布的目标行为，尚未切换产品默认值。

## 目标与取舍

在支持 Vision 前景实例分割的 Apple Silicon Mac（macOS 14+）上，用户普通安装混合后端、生成单图或启动 Gradio 时，不应为抠图安装 rembg、ONNX Runtime 或下载分割模型。Shape、Paint 仍按现有 Torch/MPS 或独立 MLX 选项运行。“系统默认”指前景处理，不改变材质编码、几何算法、超分或推理设备。HEIC 输入、独立 MLX HTTP worker、训练和 Docker 分开处理。

讨论了两条路径：**A，CLI + Gradio 请求级选择**，装了兼容组的用户可在同一个 UI 进程中对一张照片比较两种引擎；**B，仅在程序启动时选择**，状态更简单，但每次比较都要重启。采用 A。保留原默认 rembg、仅给 Vision 加开关不能减轻普通安装，不满足目标。

## 用户看到的行为

- 混合 CLI 接受 `--foreground-engine auto|vision|rembg`，默认 `auto`。macOS 的 auto 选择 Vision；在需要抠图但系统版本不支持、桥接库不可用、没有检测到主体或得到空掩码时，说明原因以及使用透明图或显式安装兼容组的方法。不得静默切到另一引擎、联网重试或在运行时安装包。非 macOS 的 auto 保持原引擎；显式 Vision 在不支持的平台报错。
- 混合 Gradio 在支持的 Mac 默认显示“系统默认（Vision）”。只有装了兼容依赖的环境才显示 rembg 并可直接切换；安装新依赖后需重启一次以刷新可选项。依赖可见性与模型已缓存是两回事；显式 rembg 沿用旧模型的缓存/获取行为并予以说明。若通过启动参数指定引擎，则作为该 UI 的初始值；选择只影响这次提交，不修改其他会话或全局 worker。服务启动不创建 rembg session、不下载抠图权重。
- 默认保留有内容的透明蒙版；不透明 RGB **或全不透明 RGBA** 做前景提取。全透明输入报错。Vision 对 EXIF 方向的处理与独立后端一致。把 Mac UI 目前默认勾选的“Remove Background”明确为可选的“重新抠图”：默认不强制覆盖已有 alpha，勾选才忽略已有蒙版重算。引擎和是否重算是两个不同设置。多视图若经过该入口则逐个非空视图应用同一请求的选择；不新增多视图产品支持。非 Mac 界面保留原默认值。
- macOS 的 `auto` 和 `vision` 都把同一张规范化 RGBA 直接交给 Shape 与 Paint。不论照片实际调用了 Vision，还是机器人沿用已有透明边缘而完全没调用分割器，这条规则都相同；后者在诊断中记为保留、实际引擎为空。不能为 Paint 重新读原文件。显式 `rembg` 与非 Mac 路径保留原来的混合 CLI Paint 取图约定（Shape 用处理结果，Paint 读原图），以免把变更后的纹理误称为旧结果复现。UI 两个生成按钮均传递本次选择；诊断记录请求值、实际引擎和动作（保留/提取/重算），可追踪到生成结果。

## 安装与实现边界

- 复用独立 MLX 已验收的 Vision 提取与像素缓冲区读取；共享前景逻辑不导入 Torch、MLX 或 Gradio，也不得因选择 Vision 就导入 rembg。兼容路径保留旧混合 BackgroundRemover 的模型、参数及透明背景颜色；独立 MLX 既有 `--foreground-model`、`--with-onnx`、默认行为和输出不变。保留已有 `BackgroundRemover` 公共导入，核对 Shape 的 minimal demos 和 Torch API worker，避免删掉一个必装包后连导入都失败。CUDA 的 worker 保留旧行为，不把 HTTP API 迁移到 MLX。
- 已有的无参数 `BackgroundRemover()` 保留旧引擎语义（包括 API 使用方），延迟加载 rembg；显式使用旧接口但没有安装兼容组时提示安装。两个 Shape minimal demo 目前会导入该类，即使实际生成没用到它；只验证这一导入无需 ONNX，不重写这些上游示例。此次不发布新的 macOS HTTP 推理能力。
- macOS 根项目默认 `torch`、`shape` 和带 `ui` 的混合安装使用 Vision 桥接，不引入 rembg/ONNX。为混合后端新增独立的显式组 `hybrid-foreground-onnx`，保持旧混合锁版本（rembg 2.0.65 / onnxruntime 1.16.3）；独立 MLX 的 `foreground-onnx` 保持其锁版本（2.0.59 / 1.20.1）。不得用放宽冲突、变更独立版本或隐藏未满足依赖来让解析通过。Windows x64 的前景组和 CUDA pip 安装不变；不承诺混合 Paint 去除 OpenCV。
- 兼容安装示例应保留已编译的 editable rasterizer，例如 `uv sync --locked --inexact --group ui --group hybrid-foreground-onnx`。已装过旧包的环境可能保留它们；默认依赖是否精简以全新环境的精确同步为准。不对现有 venv 运行清包；README 写明相应安装、默认值和兼容组，不混用两套 venv。
- 具体共享模块位置、session 缓存和 UI 控件类型交给实现者。对缺包、旧系统、不可用模型或 Vision 失败均应在执行相应操作时给出可处理的错误，不能隐式更改引擎。CLI 显式选了未安装的引擎，应尽早报错，无须先加载 3D 模型。

## 验收与停止条件

1. **安装与启动**：从当前锁在新的隔离环境测试默认混合、混合 + UI（两者都不含 rembg/onnxruntime）与混合 + UI + 兼容组（显式切换有效）。另外检查仅 Shape、独立 MLX 默认及 ONNX 组和 Windows 锁解析。实际启动 CLI 和 localhost Gradio；确认默认启动和 Vision 请求没有加载 ONNX、没有向模型缓存写入分割权重。OpenCV 不纳入混合环境的排除列表。
2. **图像契约**：用归档的透明机器人、细叶芦荟和咖啡原图，固定输入哈希、EXIF 方向、机器、随机种子和生成配置。机器人自动模式保留 RGBA 像素；两个不透明输入的 Vision alpha 与同机现有独立 Vision 路径逐像素对照。旧引擎用同输入、模型缓存与参数对照改动前的混合路径。另以合成图验证全透明、全不透明 RGBA、强制重算、无主体和缺包行为。
3. **产品验收**：同引擎的行为回归与跨引擎的质量比较分开。使用同配置串行生成上述三图；对不透明图同时比较两种引擎的 alpha、四视图轮廓和最终带材质 GLB，检查叶尖是否消失、杯柄开口是否被填、背景是否进入主体。报告几何、纹理、耗时和峰值内存。生成记录注明 CLI Paint 输入差异；跨引擎归因比较用相同的下游取图策略。不同分割器不要求 GLB 字节相同；同一算子的既有质量门槛保持不变。发现主体缺失或明显退化则保留对照、暂停切换默认值并提交结果审看。
4. **真实 UI 和回归**：在无 ONNX 的 UI 完成一次真实请求；在兼容环境同一服务进程先选 Vision 后选 rembg，核对两份结果的实际引擎，并检查并发/交错提交不串用选择。Shape-only 和 Shape + Paint 两个按钮都须覆盖。运行宿主与独立 MLX 回归；GPU 检查沿用原 `run_checked.py` 和 `.gpu.lock`，不得放宽预检。权重、旧 venv、历史 GLB 和对照文件均保留。完成验收后再合并、推送与更新交接。
