# EdgeIntelligenceAnythingPy

面向边缘智能视觉任务，覆盖图像分类、视觉目标定位以及图像与视频分割：

- **ClassifyAnythingPy**（`application/ClassifyAnything/`）：使用合成图像训练 Vision Transformer（ViT），完成自定义图像分类。
- **LocateAnythingPy**（`application/LocateAnything/`）：基于 NVIDIA Eagle 与 LocateAnything，通过自然语言定位目标、文字和 GUI 元素。
- **SegmentAnythingPy**（`application/SegmentAnything/`）：基于 Meta SAM 3，通过文本或视觉提示分割图像与视频中的目标并进行跟踪。

## 架构

本项目是面向边缘智能的机器视觉工具链，整体按「数据标注 → 模型训练 → 模型推理服务」三层组织，形成从图片入库、标注与数据集导出，到模型训练和在线推理的完整闭环。

| 层 | 位置 | 职责 |
| --- | --- | --- |
| 数据标注 | `src/edgeintel_dataset_service` | 本地 HTTP / 桌面服务：扫描图片入库、分类/检测/分割标注、SAM3 点/框提示智能分割、数据集管理与统计，导出 X-AnyLabeling、YOLO、COCO 格式 |
| 模型训练 | `TrainingWeb/`、`application/ClassifyAnything/` | 浏览器内使用 TensorFlow.js 训练分类、定位、分割模型并导出 `model.json`；PatchCore 无监督异常检测建库与热图；PyTorch 微调 ViT 图像分类模型 |
| 模型结构可视化 | `ModelViewer/`、`tools/sync_netron.py` | 内置 Netron 9.4.0 浏览器子集，查看训练记录、断点与推理 Space 的模型结构；支持 TFJS LayersModel / GraphModel |
| 离线单文件工具 | `tools/` | 独立 EXE：PatchCoreBrowser 无监督异常检测、SAM3 ONNX 分割工作台，双击即用，不依赖 Python / Node / 网络 |
| 模型推理服务 | `src/edgeintel_dataset_service` | MQTT 订阅 `segment` / `classify` / `locate` 请求并同步返回结果，同时提供 HTTP 接口；定位与分割可分别接入 LocateAnything、SAM 3；未接入模型时由「人工处理」队列兜底 |
| 命令行 / 自动化 | `src/edgeintel_dataset_service/cli.py` | `edgeintel-cli` 与 `--cli` 参数、`POST /api/cli`，并可用 MQTT 命令主题远程执行同一套命令 |

```text
图片 / 相机
   ↓
数据标注（数据集与标签）
   ↓
模型训练（TensorFlow.js / PyTorch）
   ↓
模型推理服务（HTTP / MQTT）
   ↓
下游调用方
```

启动标注与推理服务：

```bash
uv sync
uv run edgeintel-dataset-service          # 桌面窗口模式
uv run edgeintel-dataset-service --serve  # 仅启动 HTTP 服务
```

默认 Web 地址为 `http://127.0.0.1:19090`，MQTT 默认连接 `127.0.0.1:8907`。

扫描存图目录时支持 AVIF 与动画 AVIF：静态 AVIF 按原格式入库；动画 AVIF 会自动按帧还原成独立 JPEG 图片（文件名形如 `xxx.avif#f0001`），每帧单独入库、独立标注。`data/config.json` 中 `animated_max_frames`（默认 0，表示不限制）控制单个动画最多拆多少帧，`animated_frame_quality`（默认 95）控制拆帧 JPEG 质量。AVIF 解码依赖 Pillow ≥ 11。

## 数据交换格式

标注、训练与推理之间的数据交换统一采用 **X-AnyLabeling** JSON 格式：

- 图片只通过 `imageData` 字段传递（Base64 编码），不使用 `imagePath`；导出时 `imagePath` 恒为空字符串。
- `imageData` 支持 AVIF 格式图片，可在保证画质的同时显著减小体积。
- 每次交换数据都必须携带 `imageData`，即使接收方只关心标注信息。
- 为节省带宽，`imageData` 可以使用一张全白的 AVIF 图片作为占位图，此时只交换标注，不传输真实图像内容。

## 数据集快照

数据集详情页提供「数据集快照」，用于锁定某一时刻的图片与标注状态，便于训练复现和变更审计。

- 快照记录图片数、已标注数、总体积、类别与划分统计，以及内容指纹（图片哈希、划分、类别、标注保存时间与形状数的 SHA-256）。
- 列表会与当前数据集实时比对，显示「一致 / 已变化」；「对比」可查看图片、标注、类别和体积的增量。
- 快照只保存元数据与指纹，不复制图片 BLOB，创建开销小，可对同一数据集保留多个历史版本。
- 接口：`GET/POST /api/datasets/{id}/snapshots`、`GET/DELETE /api/dataset-snapshots/{sid}`、`GET /api/dataset-snapshots/{sid}/compare`。

## 内置示例数据集

数据标注页左侧「导入内置示例数据集」会一次性生成三个最小示例数据集（Pillow 内存绘制，无需外部文件）：

| 数据集 | 任务 | 内容 |
| --- | --- | --- |
| 内置示例·分类（手写数字） | classify | 0-9 手写风格数字，10 类 × 5 张，64×64 |
| 内置示例·检测（几何形状） | locate | 圆形/方形/三角形，24 张，矩形框标注 |
| 内置示例·分割（几何形状） | segment | 圆形/方形/三角形，18 张，多边形标注 |

重复导入按数据集名称跳过。分类数据集导出 X-AnyLabeling 时按类别生成子目录，可直接用 `TrainingWeb` 的分类训练；检测/分割导出后用同一页面训练。MQTT `description` 含 `_test` 的请求仍走内建自测，便于推理点检。

## 人工处理（无模型时的推理兜底）

模型尚未训练或接入时，推理服务可切换到人工处理模式：MQTT 请求不直接返回自动结果，而是进入工作台「推理管理器 → 人工处理」标签页的队列，由操作员在倒计时内完成标注并回执。

```text
VisionPro 工具块 / 产线设备
   ↓ MQTT 请求（imageData + task + label + description）
人工处理队列（默认 60s 倒计时，按 imageHash 匹配）
   ↓ 操作员在右侧标注编辑器完成 edit-region 标注
MQTT 回执（shapes: rotation / polygon / rectangle）
   ↓
VisionPro 翻译为 Record / PanDuan / BLXM
```

- 左侧队列展示 classify / locate / segment 请求、标签、描述、主题与实时剩余时间；超时自动回执 `flags.status=failed`，设备侧按 NG 处理。
- 标注编辑器复用数据标注页面（X-AnyLabeling 格式），支持旋转矩形、多边形、分类标签；分类任务未画框时自动以整图矩形回执。
- 提交后按请求的 `imageHash` 发布结果，同时把图片与人工标注归档到「人工处理标注」数据集，可直接用于后续训练和导出。
- `description` 中包含 `_test` 的请求继续走内建自动测试，便于联调 MQTT 链路。
- 配置项位于 `data/config.json`：

  ```json
  "human": { "enabled": true, "timeout_ms": 60000, "dataset_name": "人工处理标注" }
  ```

  接入模型后把 `human.enabled` 改为 `false`，请求即回到自动推理分支，无需修改上下游。

## TensorFlow.js 本地训练与推理

`TrainingWeb/index.html` 提供离线浏览器训练与推理，支持图像分类、目标定位和前景分割。分类按子目录读取图片；定位和分割读取图片及 JSON 标注。训练后导出 `model.json`、`weights.bin` 和 `train_config.json`，再在推理页同时导入这三个文件。

训练数据除了选择本地文件，还可以在通过工作台 `/training/` 打开训练页时，直接在「1. 训练数据」中从**数据集管理器**选择数据集：页面会自动下载图片、读取并转换 X-AnyLabeling 标注（分类按 `classifyLabel` 归类，定位/分割按标注形状生成框与掩码），跳过未标注图片，无需先手动导出。以 `file://` 方式打开时该入口自动隐藏，仍使用本地文件。

分类训练可选两种模型结构：轻量 CNN，或移植自 `reference/vit-mnist-tfjs` 的 **ViT（Vision Transformer）**。ViT 采用 `PatchEmbed → CLS+位置编码 → N×TransformerBlock → Linear`，训练使用 AdamW（解耦权重衰减）+ 余弦退火学习率 + 标签平滑 + 全局梯度裁剪，可选随机旋转/平移增强；层数、嵌入维度、Patch 大小、注意力头数、Dropout 等参数均可在训练页调整。导出的 ViT 模型在推理页会自动识别 `train_config.json` 中的 `arch: "vit"` 并做 softmax 输出。

目标定位训练同样可选两种结构：轻量网格 CNN，或移植自 `reference/nanodet-plus-tfjs` 的 **NanoDet-Plus**（ShuffleNetV2 主干 + GhostPAN 特征金字塔 + 共享检测头，QFL + DFL + GIoU 损失，静态/动态分配器与 NMS 解码）。动态分配首轮使用静态预热，若预测框未收敛导致零正样本会自动回退静态；训练同时支持 EMA 权重平滑（评估与导出使用 EMA 权重）。导出的 NanoDet 模型在推理页根据 `detArch: "nanodet"` 自动使用对应解码。

此外，定位页提供 **YOLO26 工作台**入口：按 `reference/yolo26-tfjs` 的结构逐模块构建 YOLO26n/s/m，补齐端到端检测训练（IoU top-k 分配 + BCE + CIoU）与推理，详见下文「YOLO26 训练与推理工作台」。

分割训练支持两种方式：默认训练轻量 **U-Net-lite**；也可切换到移植自 `reference/nanosam-tfjs` 的 **NanoSAM（MobileSAM ViT-T）提示式分割**，加载 `TrainingWeb/models/nanosam/` 自带权重（约 37 MB）后，在图片上点选正/负点或拖拽画框生成掩码，并导出 X-AnyLabeling 多边形标注 JSON 或二值掩码 PNG，再把标注与图片交给 U-Net-lite 训练。图像编码只需一次，后续提示仅运行解码器。

训练页还内置了三套可独立打开的完整特征工具（弹层或新窗口）：

- **SIFT 特征定位**（`TrainingWeb/sift/`）：移植自 `reference/sift-tfjs`，支持 SIFT 关键点/描述子提取、Lowe 比率匹配、相似度、模板缓存评估、BoVW 词袋训练、匹配定位框与分类器导入导出，适合少样本、可解释的定位测试。
- **DeDoDe v2 特征定位**（`TrainingWeb/dedode/`）：移植自 `reference/dedodev2_tfjs`，U-Net 关键点检测、概率热力图、训练期 NMS / 逐对 top-k / 覆盖率正则，支持 20 步训练冒烟与模型 JSON 存取。
- **NanoSAM 提示式分割工作台**（`TrainingWeb/nanosam/`）：完整浏览器 Demo，上传本地图片后点/Shift+点/拖框提示，查看 3 个候选掩码、得分、前景面积与编解码耗时；WebGPU 优先，设备丢失时自动回退 WebGL/CPU。

定位与分割工具入口均出现在对应训练任务（`?task=locate` / `?task=segment`）的配置区，不改变原有 CNN / U-Net 训练流程。

### PatchCore 无监督异常检测（训练页）

`TrainingWeb/patchcore/` 是 `tools/patchcore-browser` 完整功能在训练模块内的浏览器实现，入口为训练页配置区的「PatchCore 无监督异常检测」卡片，三个任务（`?task=classify|locate|segment`）下均可见，弹层或新窗口打开，不依赖 WebView2 / .NET / 本地服务。

- 训练：内置 Grid 动画 AVIF（264 帧正常样本）或自选正常样本动画；「训练输入」可选模型尺寸（默认 64px）或原图尺寸（居中裁成 32 的整数倍），原图尺寸训练后检测自动沿用同一尺度；patch 池默认上限 50 000，先按帧蓄水池均匀采样再做 Coreset。
- 推理：普通图片、静态 AVIF、动画 AVIF 逐帧检测，可选随模型或原图尺寸；输出异常分数、判定、patch 网格、memory bank、编解码耗时与热图。
- 评估：内置 Grid 正常 / 缺陷帧，计算图像级 AUROC、最佳 F1 与阈值；支持随机合成样例快速点检。
- 数据与权重：`TrainingWeb/patchcore/model/` 为内置 tiny 主干与 memory bank（约 340 KB），`dataset/grid/` 为 Grid 数据集（约 8.5 MB）；替换 `model/model.json`、`bank.bin` 与主干 `manifest.json` + `weights.bin` 即可换用真实模型。
- WebGL 后端即可运行，适合离线 CPU / 集显环境；工业精度需换用 ImageNet 预训练主干。

## SAM3 智能分割（标注页）

标注页工具栏新增「SAM3 智能分割」按钮，弹层内嵌 `static/sam3.html`，完整复刻 `tools/sam3-onnx-browser` 的交互：本地 ONNX Q4F16 模型、点/负点/框选提示、动画 AVIF 逐帧、掩码叠加、PNG 与 X-AnyLabeling JSON 导出，并可直接把多边形导入当前标注画布。

- 模型：`pretrain_models/sam3_onnx/onnx/` 下的 `vision_encoder_q4f16.onnx` 与 `prompt_encoder_mask_decoder_q4f16.onnx`（含 `.onnx_data`，约 289 MB）；`onnxruntime` 作为 Python 依赖，CPUExecutionProvider 离线推理。
- 首次分割会编码 1008×1008 图像特征（约 1–3 分钟，视 CPU 而定），同一图片同一帧的后续提示只运行解码器（数百毫秒）；服务按图片 + 帧缓存嵌入，最多保留 3 帧。
- 支持 PNG / JPEG / BMP / TIFF / GIF / AVIF；动画 AVIF 按帧切换，坐标始终对应原始分辨率。
- 导出：叠加图 PNG、黑白掩码 PNG、叠加/掩膜 X-AnyLabeling JSON（图片以 AVIF 内嵌）；「导入到标注」把掩码多边形写入当前标注页，保留 `polygon` 形状，按 `Ctrl+S` 保存到数据集或导出。
- API：`POST /api/sam3/images`、`POST /api/sam3/segment`、`POST /api/sam3/export`、`GET /api/sam3/images/{id}/frame`、`GET /api/sam3/result/{id}/{frame}/mask.png`，均走现有 `token` 鉴权。
- 独立打开：`/sam3` 或 `/sam3?image=/path/to/image.avif`（同源 URL），也可在弹层中「新窗口」打开。

## YOLO26 训练与推理工作台

`TrainingWeb/yolo26/` 是 `reference/yolo26-tfjs` 的完整移植与功能补全：原参考工程只提供结构与前向，这里补齐了分类、定位、语义分割三条任务链，训练与推理都在浏览器本地完成。

- **结构**：保留 YOLO26 的 YAML 解析、`Conv/BN/SiLU`、`C3k2`、`SPPF`、`C2PSA`、`Detect`（end2end 双分支）等实现，新增 `Classify` 与 `SemanticSegment` 头，以及训练必需的 He 初始化、BatchNorm 训练态统计与 running 统计更新。
- **任务**：分类使用 `yolo26-cls.yaml`，定位使用 `yolo26.yaml`，分割使用 `yolo26-sem.yaml`；输入尺寸、尺度（n/s/m）、epoch、batch、学习率与权重衰减均可调。
- **训练**：分类为带标签平滑的交叉熵；定位为 IoU top-k 分配 + BCE + CIoU；分割为逐像素交叉熵（背景为第 0 类），优化器为 Adam + 余弦退火，并按 epoch 计算准确率 / Macro-F1、mAP@0.5、像素准确率 / mIoU。
- **数据**：支持数据集管理器（`/api/datasets`）与本地目录。分类按子目录分班；定位读取 X-AnyLabeling 的 rectangle/rotation/polygon；分割把多边形或矩形栅格化为多类掩码。页面内置 16 张合成图的演示数据，便于离线冒烟。
- **推理**：分类输出 Top-5；定位绘制检测框并显示置信度；分割叠加彩色掩码、统计各类占比并导出掩码 PNG。
- **模型**：导出 `yolo26-<task>-manifest.json` + `weights.bin`（含配置、类别、参数顺序与 BN 统计），可重新导入继续推理。
- **集成**：训练页三类任务的配置区均有「YOLO26 训练 / 推理工作台」卡片，按当前 `?task=` 打开对应任务；弹层与 SIFT/DeDoDe/NanoSAM 共用交互。
- **许可证**：YOLO26 结构与上游 Ultralytics 代码为 AGPL-3.0，本工作台仅用于内部验证与研究，商用前请确认合规边界。

工作台「训练管理器」已通过 `/training/` 内嵌该页面，启动后无需另外打开浏览器。也可以直接用 Chrome 或 Edge 打开 `TrainingWeb/index.html`，无需安装 Python 依赖或启动服务器。训练和推理均在本地执行，不会上传图片；训练页默认使用 WebGL 后端，也可切换到 WebGPU（Chrome/Edge 113+，不可用时自动回退 WebGL）。NanoSAM 的“加载内置权重”通过 fetch 读取，需以 HTTP 方式打开页面（例如 `python -m http.server`）；以 `file://` 打开时请在页面中手动选择 `manifest.json` 与 `weights.bin`。

## 训练 → 推理最小闭环（Space）

工作台现在提供一条从浏览器训练到 MQTT 推理的最小链路：

1. 在「训练管理器」选择**图像分类**，使用轻量 CNN 训练并等待验证指标出现。
2. 点击「发布到推理管理器」，输入 Space 名称。训练页会把 `model.json`、`weights.bin`、`train_config.json` 写入 `data/spaces/<spaceId>/`。
3. 打开「推理管理器」，在「推理 Space」卡片中勾选「启用」。模型会加载并预热，状态变为「就绪」。
4. 复制卡片上的请求主题（默认 `/justsmart/edgeintelligence/space/<spaceId>/classify/raw`），向该主题发布包含 `imageData` 的 JSON 即可获得回执。

```json
{
  "imageHash": "demo",
  "task": "classify",
  "description": "工位A",
  "imageData": "data:image/png;base64,...."
}
```

回执中 `flags.engine` 为 `space`，`flags.space` 为 Space ID，`flags.label` / `flags.confidence` 为分类结果，`shapes` 为覆盖整图的矩形标注。卡片上可调整置信度阈值、重载模型或删除 Space。

### 手机拍照 Demo

`demo/` 提供单文件移动端页面和配套服务器，用来验证“训练 → 推理 → 应用”的完整闭环。页面内置最小 MQTT 3.1.1 客户端，通过同端口 `/mqtt` 的 WebSocket 桥接到本机 Mosquitto（默认 `127.0.0.1:8907`），不依赖外部 CDN。

1. 启动工作台并确保 MQTT 推理服务已运行（示例使用 `19191`）。
2. 导入并启用演示模型 `test-cnn`（红/绿/蓝三分类）：

```powershell
python demo/install_space.py --service http://127.0.0.1:19191
```

3. 启动 Demo 服务器，它会监听随机高端口并打印本机、局域网访问地址：

```powershell
python demo/server.py --service http://127.0.0.1:19191
```

4. 手机与电脑在同一局域网，打开打印出的 `http://<局域网IP>:<端口>/`，点「拍照 / 选择图片」，再点「开始分类」。没有手机时可用页面上的红/绿/蓝示例图验证。
5. 页面把图片缩放到最长边 640 像素后以 JPEG data URL 发布到 `/justsmart/edgeintelligence/space/test-cnn/classify/raw`，收到 `flags.isResponse` 回执后显示标签、置信度和 Top 概率。

如果工作台运行在 `19090`，把上述命令的 `--service` 改为 `http://127.0.0.1:19090`。Windows 防火墙可能拦截局域网访问，需要在首次运行时允许 Python。

当前最小实现的范围：

- 任务：仅图像分类；模型：仅 TrainingWeb 的轻量 CNN（`arch: "cnn"`）。
- 推理：Python NumPy 直接执行 TFJS LayersModel，不需要 TensorFlow 或 Node。
- 预处理/后处理：由 Python 内置逻辑完成；QuickJS 脚本接口留待下一阶段。
- 未启用、缺少图像、模型错误、主题冲突等都会返回明确错误码，不会阻塞其他 Space。

## 模型结构可视化

工作台的训练记录、断点（检查点）与推理 Space 中，每个模型产物都带一个「结构」按钮，点击后在弹层中打开内置的 **Netron 9.4.0** 查看器（源码同步自 `reference/netron-main`），离线渲染层拓扑、张量形状与权重分组，无需安装 Netron 桌面版，也不访问外网。

- 服务端静态路由：`/viewer/*` 提供 `ModelViewer/` 页面与 Netron 资源。
- 查看器参数：`/viewer/?url=<model.json 地址>&identifier=<产物标识>&title=<标题>&source=training|space|checkpoint&theme=light`；工作台自动附带访问令牌。
- 模型产物 API：按训练记录、Space、检查点返回可访问的 `model.json` / `weights.bin` 地址，查看器按需懒加载权重，大模型也能快速出图。
- TFJS 解析器：识别 `Sequential`、`Functional` 与 GraphModel 的 `modelTopology`，补齐 `model_config`、权重清单与元信息；无法解析时回退到 Netron 原始 JSON 查看。
- 同步脚本：`python tools/sync_netron.py` 可从 `reference/netron-main` 重新复制浏览器子集（各格式解析器、`view.js` 等）并幂等打补丁，升级 Netron 时只需重跑脚本。
- 打包：`build_exe.py` 与 `EdgeIntelligenceStudio.spec` 已包含 `ModelViewer/`，离线部署无需额外文件。

## 离线单文件工具

`tools/` 下有两个与主工作台解耦的 Windows 工具，产物均为单文件 EXE，运行不依赖 Python、Node 或网络，也不参与 `EdgeIntelligenceStudio` 的打包。两者都基于 .NET Framework 4.8，用 `build.ps1` 构建（`dist/` 已被根 `.gitignore` 忽略）。

### PatchCoreBrowser — 无监督异常检测

把 `reference/patchcore-tfjs` 的 TF.js 实现封装为独立工具：EXE 内嵌网页、TF.js 运行时、主干权重、memory bank、示例图片与 WebView2 外壳，双击即用。

- 目录：[tools/patchcore-browser](file:///d:/JustStupid/edgeintelligence%E8%BE%B9%E7%BC%98%E6%99%BA%E8%83%BD_2611220841/tools/patchcore-browser)，产物 `dist/PatchCoreBrowser.exe`（约 12 MB）。
- 训练：可选内置 Grid 动画 AVIF（264 帧正常样本建库），或自选正常样本动画；「训练输入」支持模型尺寸（默认 64px）与原图尺寸（居中裁成 32 的整数倍），原图尺寸训练后检测自动沿用同一尺度。
- 推理：支持普通图片、静态 AVIF 与动画 AVIF 逐帧检测；「推理输入」可选随模型或原图尺寸；右侧输出异常热图（双线性放大 + 高斯平滑 σ=4）。
- 评估：内置 21 张正常帧与 57 张缺陷帧，可计算图像级 AUROC、最佳 F1 与判定阈值。
- 替换模型：把 `model.json`、`bank.bin`（及主干权重）放到 EXE 同级的 `model/` 即可，详见工具目录内的 `README.md`。

### Sam3SegmentationStudio — SAM3 ONNX 分割工作台

基于 WPF + ONNX Runtime 1.21 的本地分割工具，内嵌 `onnx-community/sam3-tracker-ONNX` 的 Q4F16 量化权重（1008×1008），全程 CPU 离线推理。

- 目录：[tools/sam3-onnx-browser](file:///d:/JustStupid/edgeintelligence%E8%BE%B9%E7%BC%98%E6%99%BA%E8%83%BD_2611220841/tools/sam3-onnx-browser)，产物 `dist/Sam3SegmentationStudio.exe`（约 306 MB，权重已内嵌）。
- 提示：支持正/负点与框选拖拽，可反复调整提示后重新解码掩码。
- 图片：支持 PNG / JPEG / BMP / TIFF / GIF / AVIF，动画 AVIF 可逐帧浏览与分割。
- 导出：黑白掩码 PNG、叠加图，以及内嵌 AVIF 图片的 X-AnyLabeling JSON，可直接进入数据标注与训练流程。
- 构建依赖 `pretrain_models/sam3_onnx/onnx/` 下的 4 个 ONNX 文件（约 289 MB，已被 `.gitignore` 的 `*.onnx*` 规则排除），缺失时 `build.ps1` 会直接报错。

两个工具的完整功能已分别合并进主工作台：PatchCore 在训练页、SAM3 在标注页。`tools/` 下的独立 EXE 继续保留，用于单机分发、现场排障或不便启动主程序的场景；两条路径共享同一套浏览器实现与 ONNX 权重。

## 命令行与 MQTT 命令

除工作台界面外，服务提供一套统一命令，便于产线点检和自动化脚本调用：

```bash
# 本机 CLI（安装后可用 edgeintel-cli）
edgeintel-cli --url http://127.0.0.1:19090 status
edgeintel-cli --url http://127.0.0.1:19090 datasets
edgeintel-cli --url http://127.0.0.1:19090 spaces
edgeintel-cli --url http://127.0.0.1:19090 infer <Space> demo/a.png

# 以 CLI 模式启动服务
uv run edgeintel-dataset-service --cli
```

- HTTP：`POST /api/cli`，请求体为 `{"command": "status", "args": []}` 或 `{"line": "status"}`，成功返回 `{"ok": true, "command": "...", "result": {...}}`，失败返回 `{"ok": false, "error": "..."}`。
- MQTT：向 `/justsmart/edgeintelligence/cli/raw` 发布纯文本命令或同样的 JSON，回执发布到同名主题并带 `flags.isResponse=true`，可直接用 `mosquitto_pub` 点检。
- 命令：`help`、`ping`、`status`、`datasets`、`spaces`、`space <id|名称>`、`space-enable <id|名称> <on|off>`、`space-reload`、`infer <Space> <图片路径>`、`logs [行数]`、`checkpoints`；参数与 `edgeintel-cli --help` 一致。
- MQTT 服务会把自身回执与 CLI 命令分流，避免回执再次进入命令分发形成自反馈。

## ClassifyAnythingPy

`application/ClassifyAnything/classify-anything-main.zip` 包含完整源码、Poetry 依赖锁文件、训练配置和使用说明。

- 基于 `google/vit-base-patch16-224` 微调图像分类模型
- 训练图像按类别存放在不同子目录中，无需手动标注
- 使用 Hugging Face Transformers、PyTorch 和 Datasets
- 支持准确率评估、TensorBoard 日志与训练指标可视化
- 支持单张图片预测和目录批量推理

### 快速开始

建议使用 Python 3.11，并先安装 [Poetry](https://python-poetry.org/docs/#installation)。

```bash
unzip application/ClassifyAnything/classify-anything-main.zip
cd classify-anything-main
poetry install
```

在 `config.yaml` 中配置数据目录、基础模型和训练参数。训练数据结构如下：

```text
artificial_data/
├── cats/
│   ├── 001.jpg
│   └── 002.jpg
└── dogs/
    ├── 001.jpg
    └── 002.jpg
test_data/
├── cats/
└── dogs/
```

开始训练：

```bash
poetry run python src/classification_utils/fine_tuning_vit.py
```

模型默认保存到 `outputs/vit-finetuned`。如需推送到 Hugging Face Hub，请通过环境变量提供访问令牌和模型名称，并在 `config.yaml` 中启用 `push_to_hub`：

```bash
export HUGGINGFACE_TOKEN="your_token"
export HUB_MODEL_NAME="your_namespace/your_model"
```

Windows PowerShell 可使用 `$env:HUGGINGFACE_TOKEN="your_token"` 和 `$env:HUB_MODEL_NAME="your_namespace/your_model"`。不要将真实令牌写入源码或提交到仓库。

### 图像推理

训练完成后，可通过 `ImageClassifier` 加载本地模型或 Hub 模型：

```python
from src.inference import ImageClassifier

classifier = ImageClassifier(
    hub_model_name="outputs/vit-finetuned",
    base_model_name="google/vit-base-patch16-224",
)

label = classifier.predict_single_image("path/to/image.jpg")
print(label)
```

批量推理支持 PNG、JPG、JPEG 和 WebP 图片。首次下载模型或推送到 Hub 时需要网络连接；训练能否使用 GPU 取决于本机 PyTorch 与 CUDA 环境。

## LocateAnythingPy

`application/LocateAnything/Eagle-main.zip` 收录 NVIDIA Eagle 项目源码，其中 `Embodied` 提供 LocateAnything 模型。目录同时包含论文 `2605.27365v2.pdf` 和 arXiv 源文件。

- **并行边界框解码（PBD）**：将完整边界框或点作为原子单元，在一次前向传播中预测坐标。
- **通用视觉定位**：支持目标检测、指代表达定位、密集目标检测、OCR 文字定位、GUI 元素定位和点定位。
- **混合推理**：默认使用快速并行模式，在输出不可靠时回退到自回归模式。
- **高效适配**：提供 LoRA 视觉提示微调脚本与批量推理运行时。

解压并安装：

```bash
unzip application/LocateAnything/Eagle-main.zip
cd Eagle-main/Embodied
pip install -e .
```

基础推理示例：

```python
from PIL import Image
from locateanything_worker import LocateAnythingWorker

worker = LocateAnythingWorker("nvidia/LocateAnything-3B")
image = Image.open("example.jpg").convert("RGB")

print(worker.detect(image, ["person", "car", "bicycle"])["answer"])
print(worker.ground_multi(image, "people wearing red shirts")["answer"])
print(worker.detect_text(image)["answer"])
```

详细安装选项、GPU 运行时、训练和评估方法见压缩包中的 `Embodied/document/lam/README.md`。代码采用 Apache 2.0 许可证，模型权重采用 NVIDIA 模型许可证。

## SegmentAnythingPy

`application/SegmentAnything/sam3-main.zip` 收录 Meta **SAM 3（Segment Anything with Concepts）**源码；目录同时包含论文 `2511.16719v2.pdf` 和 arXiv 源文件。

- **概念分割**：根据简短文本或图像示例，分割开放词汇概念的全部实例。
- **多种提示方式**：支持文本、点、边界框和掩码提示。
- **图像与视频**：统一完成目标检测、实例分割、视频跟踪和交互式修正。
- **丰富示例**：提供图像、视频、批量推理和评估 Notebook。

SAM 3 要求 Python 3.12+、PyTorch 2.7+、支持 CUDA 的 GPU 和 CUDA 12.6+。安装示例：

```bash
unzip application/SegmentAnything/sam3-main.zip
cd sam3-main
conda create -n sam3 python=3.12
conda activate sam3
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

下载模型前，需要在 [Hugging Face 模型页面](https://huggingface.co/facebook/sam3)申请访问权限并运行 `hf auth login`。图像文本提示推理示例：

```python
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

model = build_sam3_image_model()
processor = Sam3Processor(model)
image = Image.open("example.jpg")
state = processor.set_image(image)
output = processor.set_text_prompt(state=state, prompt="person")
masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
```

SAM 3 使用 SAM License，具体条款见压缩包内的 `LICENSE`。

## 项目结构

```text
edgeintelligence/
├── src/
│   └── edgeintel_dataset_service/   # 数据标注与模型推理服务
│       ├── server.py                # HTTP 服务与 API
│       ├── mqtt_service.py          # MQTT 推理服务
│       ├── human_service.py         # 人工处理队列与标注回执
│       ├── inference.py             # 分割 / 分类 / 定位推理
│       ├── database.py              # 数据集与标注存储
│       ├── sam3_service.py          # SAM3 ONNX 会话、提示解码与多边形导出
│       ├── tasks.py                 # 导出 X-AnyLabeling / YOLO / COCO
│       └── static/                  # 标注、数据集管理与 SAM3 页面（sam3.html）
├── TrainingWeb/                     # TensorFlow.js 浏览器训练与推理
│   ├── sift/ dedode/ nanosam/       # 定位 / 分割特征与提示式工具
│   ├── yolo26/                      # YOLO26 分类 / 定位 / 分割训练与推理
│   ├── patchcore/                   # PatchCore 异常检测（模型、Grid 数据与 TF.js 页面）
│   └── models/nanosam/              # NanoSAM 权重（manifest.json + weights.bin）
├── ModelViewer/                     # 内置 Netron 模型结构查看器
├── tools/                           # 资源同步脚本与独立单文件工具
│   ├── sync_netron.py               # 从 reference/netron-main 同步查看器子集
│   ├── patchcore-browser/           # PatchCoreBrowser 异常检测 EXE（WebView2 + TF.js）
│   └── sam3-onnx-browser/           # Sam3SegmentationStudio 分割 EXE（WPF + ONNX Runtime）
├── application/                     # 上游算法工程（源码压缩包与论文）
│   ├── ClassifyAnything/
│   │   └── classify-anything-main.zip
│   ├── LocateAnything/
│   │   ├── Eagle-main.zip
│   │   ├── 2605.27365v2.pdf
│   │   └── arXiv-2605.27365v2.tar.gz
│   └── SegmentAnything/
│       ├── sam3-main.zip
│       ├── 2511.16719v2.pdf
│       └── arXiv-2511.16719v2.tar.gz
├── reference/                       # 参考资源索引，不参与运行与打包
│   ├── patchcore-tfjs/              # PatchCore 异常检测 TF.js 移植
│   ├── lora-finetune-tfjs/          # LoRA / mLoRA 低秩微调
│   ├── minimind-o-tfjs/             # MiniMind-O 全模态 TF.js 移植
│   └── REFERENCE.md                 # 各参考工程的用途、来源与许可证索引
├── pretrain_models/                 # 本地预训练权重（ONNX 与 PyTorch，已忽略大文件）
├── launcher/                        # .NET 4.8 启动横幅源码
├── assets/                          # 图标与样式资源
├── docs/                            # 开发笔记与探索报告
├── data/                            # 数据集数据库、导出结果与配置
├── build_exe.py                     # 打包可执行程序
├── EdgeIntelligenceStudio.spec      # PyInstaller 构建配置
├── pyproject.toml
├── index.html
├── LICENSE
└── README.md
```

## 项目主页

`index.html` 是无需构建的静态介绍页，可直接在浏览器打开，也可用于 GitHub Pages。

## 许可证

本仓库采用 [MIT License](LICENSE)。第三方模型、数据集和依赖仍遵循各自许可证与使用条款。
