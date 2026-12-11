# reference 参考资源索引

本目录存放主工程用到的**上游源码、算法移植来源、文档快照与 UI 素材**，用于对照实现、排查算法细节和后续扩展。所有内容均为只读参考，**不参与 EdgeIntelligenceStudio 的运行时与打包**。

- 整理时间：2026-12-11
- 主工程：`../src/edgeintel_dataset_service`、`../TrainingWeb`
- 目录约定：同一工程的带时间戳快照命名为 `_YYMMDDHHMM`（如 `vit-mnist-tfjs_2612111155`）

## 快速总览

| 目录 | 类型 | 上游 / 版本 | 体积 | 文件数 | 在主工程中的用途 |
| --- | --- | --- | ---: | ---: | --- |
| `nanodet-plus/` | PyTorch 检测器 | RangiLyu/nanodet（main，Apache-2.0） | 2.2 MB | 243 | NanoDet-Plus 算法与配置基线 |
| `nanodet-plus-tfjs/` | TF.js 复刻 | 本项目内部（MIT） | 313.3 MB | 10 490 | 浏览器 WebGPU 训练范式、织带 OK/NG 分类 |
| `nanodet-plus-tfjs_2612101031/` | TF.js 检测开发快照 | 本项目内部（MIT） | 348.1 MB | 10 677 | 检测头/损失/分配器的直接移植来源 |
| `vit-mnist-tfjs_2612111155/` | TF.js 复刻 | 本项目内部（MIT） | 320.2 MB | 10 463 | ViT 分类模型与训练策略的来源 |
| `tfjs-master/` | TF.js 源码 | tensorflow/tfjs（Apache-2.0） | 38.9 MB | 3 561 | WebGL / WebGPU 后端实现参考 |
| `huggingface-docs/` | 算法库源码 | Transformers / Diffusers / timm / Kernels | 165.4 MB | 11 159 | PyTorch 侧模型与算子参考 |
| `nvidia-docs/` | 边缘部署参考 | NVIDIA-AI-IOT/nanosam（Apache-2.0） | 46.6 MB | 57 | Jetson + TensorRT 实时分割方案 |
| `nanosam-tfjs/` | TF.js 移植 | 本项目内部（Apache-2.0，权重源自 MobileSAM） | 47.1 MB | 27 | NanoSAM/MobileSAM 提示式分割的浏览器端实现 |
| `solid-glass-main/` | UI 设计系统 | deeplethe/solid-glass（MIT） | 2.8 MB | 771 | 工作台玻璃拟态视觉语言 |
| `craft-anything-main/` | 独立桌面应用 | storytold/craft-anything（MIT OR Apache-2.0） | 29.4 MB | 1 534 | AI 辅助软件分析/重建的工程结构参考 |
| `cognex-vidi-icons/` | 图标素材 | Cognex ViDi Training UI（专有） | 0.4 MB | 55 | 图标与交互素材的视觉参考 |

总体积约 **1.32 GB**，其中约 **939 MB** 是四个 TF.js 工程的 `node_modules/`（已被根 `.gitignore` 忽略）。

---

## 1. nanodet-plus — NanoDet-Plus PyTorch 上游

超轻量无锚框目标检测器，ShuffleNetV2 主干 + GhostPAN 特征金字塔 + 共享检测头，使用 GFL（QFL + DFL）损失与动态软标签分配（DSLA/AGM）。

- 上游：<https://github.com/RangiLyu/nanodet>，许可证 Apache-2.0
- 关键文件：
  - [README.md](nanodet-plus/README.md)：模型指标、训练与部署说明
  - [config/nanodet-plus-m_416.yml](nanodet-plus/config/nanodet-plus-m_416.yml)：416 输入、80 类 COCO 配置，是 TF.js 移植的结构基线
  - `nanodet/`：主干、FPN、检测头、损失、分配器实现
  - `demo_ncnn/`、`demo_mnn/`、`demo_openvino/`：移动端/边缘部署示例
- 与主工程关系：`TrainingWeb/js/nanodet-lib.js` 的 ShuffleNetV2、GhostPAN、SharedHead 结构参数与 `config.js` 中的 `backbone/fpn/head` 字段均对齐该配置。

## 2. nanodet-plus-tfjs — 织带缺陷 OK/NG 分类复刻

把 NanoDet-Plus 的工程约定搬到 TensorFlow.js，用于 `2806-P1-织带缺陷_2612071658` 数据集的图像级 OK/NG 分类。**训练走「Node 编排 + Puppeteer 打开可见 Chrome + WebGPU」路线**，不依赖 `@tensorflow/tfjs-node` 原生绑定。

- 许可证：MIT（`package.json`）
- 关键文件：
  - [README.md](nanodet-plus-tfjs/README.md)：设计取舍、用法、训练结果
  - [config.js](nanodet-plus-tfjs/config.js)：`classNames: ['OK','NG']`、`inputSize: 64`、60 epoch
  - `train-webgpu.js` / `train.js`：WebGPU 主路径与 CPU 后备
  - `browser/train-browser.js`：浏览器端训练逻辑
  - `src/dataset.js`、`src/model.js`、`src/io.js`：解码增强、CNN 模型、自定义 IOHandler
  - `models/model.json` + `models/weights.bin`：训练产物（约 7.9 KB + 26 KB）
- 报告结果：验证集最佳 84.6%，全数据集 84.1%（OK 22/29、NG 31/34）
- 与主工程关系：其「Puppeteer 拉起浏览器 WebGPU 训练并回传权重」的思路被后续浏览器内训练方案沿用；主工程 `TrainingWeb` 不再走 Node 编排，而是直接在页面内训练。
- 注意：配置引用的数据集 `../2806-P1-织带缺陷_2612071658` **未随仓库提供**，原样执行 `npm run train:webgpu` 会找不到数据。

## 3. nanodet-plus-tfjs_2612101031 — 检测开发快照

2026-12-10 的完整检测开发快照，是主工程 NanoDet-Plus 检测实现的**直接移植来源**。与上一节的分类版不同，这里已具备完整检测头、QFL/DFL/GIoU 损失、静态/动态分配与 NMS 解码。

- 快照仓库：`nanodet-plus-tfjs_2612101031/nanodet-plus-tfjs/`，内含独立 `.git`（commit `c848b71`，2026-12-10，约 84 MB）
- [config.js](nanodet-plus-tfjs_2612101031/nanodet-plus-tfjs/config.js)：TopCam2 部件定位，4 类（护套 / 锁舌 / D环 / 扣公母）、416 输入、4 个 stride（8/16/32/64）
- 核心实现：
  - `src/nanodet.js`：ShuffleNetV2 + GhostPAN + SharedHead（约 17 KB）
  - `src/detectLoss.js`：QFL + DFL + GIoU
  - `src/detectUtil.js`：中心先验、静态/动态目标分配、解码
  - `browser/nanodet-browser.js`：浏览器版构建器（26 827 B）
  - `browser/train-browser.js`：页面内训练循环（约 35 KB）
  - `predict-detect.js`、`check-det*.js`：检测推理与校验脚本
- 与主工程关系：
  - `TrainingWeb/js/nanodet-lib.js` 与 `browser/nanodet-browser.js` 大小一致（26 827 B），为直接移植
  - `TrainingWeb/js/model-nanodet.js` 补齐训练循环、EMA、动态分配回退与导出
- 注意：
  - 目录内 100+ 个 `diag-*.js` / `diag-*.html` / `train-*.log` 是调试期产物，不是生产代码
  - `README.md` 仍是分类版的旧文档，与当前检测配置不一致，阅读时以 `config.js` 和源码为准
  - 含 `.bak`、`.cls-only`、`.gn-minK9` 等实验分支文件，建议只参考不改动

## 4. vit-mnist-tfjs_2612111155 — ViT MNIST WebGPU 复刻

把 PyTorch 版 ViT-MNIST 工程复刻到 TensorFlow.js（WebGPU），导出 layers 格式模型，并附带浏览器手写 Demo 与 Puppeteer 自动验证。

- 快照仓库：`vit-mnist-tfjs_2612111155/vit-mnist-tfjs/`，独立 `.git`（commit `c922feb`，2026-12-11）
- 模型结构（对齐 PyTorch `vit_model.py`）：
  - PatchEmbed Conv 7×7/s7 → 16 tokens，CLS + 可学习位置编码
  - 16 层 Pre-LN TransformerBlock，嵌入 96、4 头、MLP 4×、dropout 0.1
  - 参数量 1 797 130
- 训练策略：AdamW 解耦权重衰减、余弦退火、label smoothing 0.1、全局梯度裁剪 1.0、随机旋转 ±7°/平移 ±10%
- 关键文件：
  - [README.md](vit-mnist-tfjs_2612111155/vit-mnist-tfjs/README.md)
  - [config.js](vit-mnist-tfjs_2612111155/vit-mnist-tfjs/config.js)：20 epoch、batch 128、lr 1e-3、90/10 划分
  - `src/vit-model.js`（13 853 B）：自定义层与 `tf.serialization.registerClass`
  - `browser/train-browser.js`、`browser/demo.html`、`browser/demo.js`
  - `models/smoke.json` + `models/weights.bin`：冒烟训练产物
- 与主工程关系：`TrainingWeb/js/model-vit.js`（20 879 B）在其基础上扩展，训练页的 ViT 参数面板与 `arch: "vit"` 导出格式由此而来。
- 注意：配置复用 `../vit-mnist/mnist/MNIST/raw` 的 IDX 文件，该目录未随仓库提供。

## 5. tfjs-master — TensorFlow.js 源码

TensorFlow.js 官方 monorepo，包含 core、layers、converter、data、vis 及各后端实现。

- 上游：<https://github.com/tensorflow/tfjs>，Apache-2.0
- 常用参考位置：
  - `tfjs-core/`：张量、梯度、算子注册
  - `tfjs-backend-webgl/`：WebGL 后端与纹理打包
  - `tfjs-backend-webgpu/`：WebGPU 后端、命令编码与算子 WGSL
  - `tfjs-layers/`：层与模型序列化（`model.json` 拓扑）
  - `tfjs-converter/`：GraphModel 与算子映射
- 与主工程关系：`TrainingWeb/vendor/tfjs/` 放置的是 npm 发行版压缩文件（`tf.min.js`、`tf-backend-webgpu.min.js`）；本目录只用于查阅后端行为、算子支持和序列化细节。
- 注意：monorepo 各包 `package.json` 版本为占位 `0.0.0`，实际版本以 npm 发行包为准。

## 6. huggingface-docs — Hugging Face 算法库快照

| 子目录 | 版本 | 体积 | 用途 |
| --- | --- | ---: | --- |
| `transformers-main/` | 5.28.0.dev0 | 91.8 MB | ViT/Transformer 模型、Processor、Trainer 参考 |
| `diffusers-main/` | 0.44.0.dev0 | 53.2 MB | 扩散模型与调度器参考（当前未接入） |
| `pytorch-image-models-main/` | 1.0.33.dev0（timm） | 14.4 MB | 视觉主干、预训练权重与模型工厂 |
| `kernels-main/` | main 快照 | 6.0 MB | Hugging Face Kernel Hub，动态加载计算核 |

- 许可证：均为 Apache-2.0
- 与主工程关系：`ClassifyAnythingPy` 的 ViT 微调、以及后续在 PyTorch 侧替换更强主干时，可直接对照这些源码；当前服务运行与打包不依赖它们。

## 7. nvidia-docs — NanoSAM

面向 NVIDIA Jetson Orin 的实时 Segment Anything 变体：MobileSAM 图像编码器蒸馏 + TensorRT 引擎，支持点/框提示。

- 上游：<https://github.com/NVIDIA-AI-IOT/nanosam>，Apache-2.0
- 关键位置：`nanosam-main/nanosam/`、`nanosam-main/examples/`、`nanosam-main/docker/`、`nanosam-main/README.md`
- 与主工程关系：作为「分割模型边缘化部署」的参考路线（TensorRT + Jetson），当前主工程的分割训练仍是浏览器内 U-Net-lite，推理服务使用经典 CV 兜底。

## 8. nanosam-tfjs — NanoSAM/MobileSAM 的 TensorFlow.js 移植

把 `nvidia-docs/nanosam-main` 的提示式分割移植到 TF.js（WebGPU 优先，WebGL/CPU 回退），直接加载该工程自带的 `assets/mobile_sam.pt`（TinyViT + PromptEncoder + MaskDecoder，导出 979.7 万参数 / 37.4 MB）。

- 目录：[nanosam-tfjs/](nanosam-tfjs/)，许可证 Apache-2.0（权重源自 MobileSAM）
- 入口：
  - [README.md](nanosam-tfjs/README.md)：流程、结构映射、数值对齐结果与踩坑记录
  - [scripts/convert_weights.py](nanosam-tfjs/scripts/convert_weights.py)：PyTorch state_dict → `weights.bin` + `manifest.json`（BatchNorm 折叠）
  - [scripts/export_reference.py](nanosam-tfjs/scripts/export_reference.py)：PyTorch 参考输出（特征/mask/得分/掩码）
  - [src/tinyvit.js](nanosam-tfjs/src/tinyvit.js)、[src/mask-decoder.js](nanosam-tfjs/src/mask-decoder.js)：编码器与解码器
  - [predict.js](nanosam-tfjs/predict.js)、[verify-browser.js](nanosam-tfjs/verify-browser.js)：Puppeteer 编排的推理与交互验证
- 对齐结果（同一输入，示例图 dogs.jpg + 参考框）：特征 max\|Δ\| `3.8e-6`、低分辨率 mask logits max\|Δ\| `5.8e-4`、得分差 `0`、上采样后掩码 IoU `0.975`。
- 与主工程关系：**尚未接入**主工程，作为「分割模型浏览器端推理」的可运行参考；主工程当前的分割仍用 U-Net-lite。
- 注意：追求与 PyTorch 一致时踩到的几个坑（stride=2 的补边语义、`attention_biases` 实际未生效、`ConvTranspose2d` 的 bias、NHWC 展平顺序、`tf.tidy` 回收缓存的权重）都写在 README 里，改结构前建议先读。

## 9. solid-glass-main — UI 设计系统

shadcn/ui + Tailwind CSS 4 + React 19 的玻璃拟态组件库，强调「远看是实心、近看有材质」的克制玻璃质感。

- 上游：<https://github.com/deeplethe/solid-glass>，MIT
- 与主工程关系：主工程没有引入 React 组件，只在 [../assets/solid-glass.css](../assets/solid-glass.css)（7.3 KB）中借用其配色、边框、阴影与层次语言；工作台与标注页的视觉基调来源于此。

## 10. craft-anything-main — 独立 AI 逆向工程应用

纯 Rust 实现的桌面应用 / CLI / MCP 服务：通过真实检查工具分析网站、桌面应用、手机应用和游戏，再由编码代理重建并逐项比对。

- 上游：<https://github.com/storytold/craft-anything>，MIT OR Apache-2.0
- 关键位置：`crates/`（L0-L6 分层）、`apps/`、`docs/extending.md`、`AGENTS.md`
- 与主工程关系：**无代码依赖**，仅作为「工具型 AI 应用」的工程结构、分层与自动化接口设计参考。目录内 `AGENTS.md` 是该仓库的代理规则，不适用于本仓库。

## 11. cognex-vidi-icons — Cognex ViDi UI 图标素材

从 Cognex ViDi Training UI 的 WPF 程序集与插件中提取的图标、SVG 与位图资源。

- 内容：
  - `ViDi.NET.Training.UI/resources/`：brain、lab、compare-image、setting、refresh 等界面图标
  - `DynamicDataDisplay/`：曲线图控件图标（截图、适应视图、帮助、保存）
  - `ICSharpCode.AvalonEdit/codecompletion/images/`：代码补全类型图标
  - `plugins/HeatmapSegLabelGenerator.Vplugin`、`plugins/SuakitMigration.Vplugin`：插件信息与示例图
- 与主工程关系：仅作图标风格与交互素材参考，主工程前端**未直接引用**这些文件。
- 注意：来源为 Cognex 商业软件资源，**没有开源许可证**，仅限内部查阅，不要复制进产品、对外分发或提交到公开仓库。

---

## 与主工程的对应关系

| 主工程文件 | 参考来源 | 说明 |
| --- | --- | --- |
| `TrainingWeb/js/nanodet-lib.js` | `nanodet-plus-tfjs_2612101031/.../browser/nanodet-browser.js` | 文件大小一致，直接移植的构建器 |
| `TrainingWeb/js/model-nanodet.js` | 同上 `src/nanodet.js`、`detectLoss.js`、`detectUtil.js` | 训练循环、EMA、动态分配与导出为后续补齐 |
| `TrainingWeb/js/model-vit.js` | `vit-mnist-tfjs_2612111155/.../src/vit-model.js` | ViT 结构与训练策略移植并扩展 |
| `TrainingWeb/vendor/tfjs/*.js` | npm 发行版（非 `tfjs-master` 源码） | 离线运行所需的压缩构建 |
| `assets/solid-glass.css` | `solid-glass-main/` | 仅借用视觉语言，未引入 React 组件 |
| `TrainingWeb/js/model-detect.js`、`model-segment.js` | 无直接上游 | 本项目自研的轻量网格检测与 U-Net-lite |

## 许可证与合规

| 目录 | 许可证 | 再分发注意 |
| --- | --- | --- |
| `nanodet-plus` | Apache-2.0 | 保留版权与 NOTICE |
| `nanodet-plus-tfjs*` | MIT | 保留版权声明；算法概念源自 Apache-2.0 的 NanoDet |
| `vit-mnist-tfjs*` | MIT | 保留版权声明 |
| `tfjs-master` | Apache-2.0 | 保留版权与 NOTICE |
| `huggingface-docs/*` | Apache-2.0 | 保留版权与 NOTICE |
| `nvidia-docs/nanosam-main` | Apache-2.0 | 模型权重另有 NVIDIA 条款时需单独确认 |
| `nanosam-tfjs` | Apache-2.0 | 权重 `models/weights.bin` 转自 MobileSAM，保留其版权与 NOTICE |
| `solid-glass-main` | MIT | 保留版权声明 |
| `craft-anything-main` | MIT OR Apache-2.0 | 二选一，保留对应声明 |
| `cognex-vidi-icons` | 专有，无许可证 | 禁止外发与产品内使用 |

## 体积与版本库维护

- 三个 TF.js 工程各含约 313 MB `node_modules/`，已被根 [.gitignore](../.gitignore) 的 `node_modules/` 规则忽略，不会入库。
- `nanosam-tfjs` 入库 37.4 MB 的 `models/weights.bin`（转换产物，可用 `scripts/convert_weights.py` 重建）与约 9.3 MB 的 PyTorch 参考输出；调试用的 `models/reference/dbg*_*.f32` 已在本地 `.gitignore` 中排除。
- `reference/` 下已有约 **17 459** 个文件被主仓库跟踪；新增大型源码快照会显著增大仓库体积，导入前建议先确认是否只保留关键子目录。
- `nanodet-plus-tfjs_2612101031/nanodet-plus-tfjs` 与 `vit-mnist-tfjs_2612111155/vit-mnist-tfjs` 内含独立 `.git` 目录（前者约 84 MB），主仓库不会跟踪其历史；如需更新，按原仓库方式拉取后整体替换快照。
- 当前 `reference/.gitignore` 为空文件，没有实际忽略规则；如希望参考工程完全不入库，需要在此补充规则（会与现有已跟踪文件冲突，需先 `git rm --cached`）。
- 带时间戳的快照目录保留原样，便于回溯「主工程移植时对应的是哪一版」。

## 已知问题与待办

- `nanodet-plus-tfjs` 与 `vit-mnist-tfjs` 的训练配置都指向仓库外数据集（`2806-P1-*`、`vit-mnist/mnist`），脱离原开发机无法直接复现训练。
- `nanodet-plus-tfjs_2612101031` 的 `README.md` 未随检测改造更新，仍描述 OK/NG 分类，阅读时以 `config.js` 与源码为准。
- 该快照内存在大量 `diag-*`、`train-*.log` 与 `.bak` 文件，属于调试痕迹；如需精简可单独整理，不影响主工程。
- `cognex-vidi-icons` 存在许可证风险，不应复制到产品资源或公开仓库。
- `huggingface-docs`、`tfjs-master` 为上游 main 分支快照，版本会随时间漂移；引用具体行为时以快照内源码为准。
