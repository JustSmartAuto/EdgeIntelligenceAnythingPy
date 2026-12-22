# reference 参考资源索引

本目录存放主工程用到的**上游源码、算法移植来源、文档快照与 UI 素材**，用于对照实现、排查算法细节和后续扩展。所有内容均为只读参考，**不参与 EdgeIntelligenceStudio 的运行时与打包**。

- 整理时间：2026-12-11；最近更新：2026-12-13（补充 `sift-tfjs`、`dedodev2_tfjs`、`netron-main`、`yolo26-tfjs` 等，并更新接入状态）
- 主工程：`../src/edgeintel_dataset_service`、`../TrainingWeb`
- 目录约定：同一工程的带时间戳快照命名为 `_YYMMDDHHMM`（如 `vit-mnist-tfjs_2612111155`）

## 快速总览

| 目录 | 类型 | 上游 / 版本 | 体积 | 文件数 | 在主工程中的用途 |
| --- | --- | --- | ---: | ---: | --- |
| `nanodet-plus/` | PyTorch 检测器 | RangiLyu/nanodet（main，Apache-2.0） | 2.2 MB | 243 | NanoDet-Plus 算法与配置基线 |
| `nanodet-plus-tfjs_2612101031/` | TF.js 检测开发快照 | 本项目内部（MIT） | 35.0 MB | 204 | 检测头/损失/分配器的直接移植来源 |
| `vit-mnist-tfjs_2612111155/` | TF.js 复刻 | 本项目内部（MIT） | 7.2 MB | 18 | ViT 分类模型与训练策略的来源 |
| `tfjs-master/` | TF.js 源码 | tensorflow/tfjs（Apache-2.0） | 38.9 MB | 3 561 | WebGL / WebGPU 后端实现参考 |
| `huggingface-docs/` | 算法库源码 | Transformers / Diffusers / timm / Kernels | 165.4 MB | 11 159 | PyTorch 侧模型与算子参考 |
| `nvidia-docs/` | 边缘部署参考 | NVIDIA-AI-IOT/nanosam（Apache-2.0） | 46.8 MB | 72 | Jetson + TensorRT 实时分割方案 |
| `nanosam-tfjs/` | TF.js 移植 | 本项目内部（Apache-2.0，权重源自 MobileSAM） | 115.5 MB | 44 | NanoSAM/MobileSAM 提示式分割的浏览器端实现 |
| `sift-tfjs/` | TF.js 移植 | 本项目内部（MIT） | 0.1 MB | 11 | SIFT 特征提取/匹配/BoVW 的来源 |
| `dedodev2_tfjs/` | TF.js 移植 | 本项目内部（MIT） | 0.1 MB | 14 | DeDoDe v2 关键点检测与训练的来源 |
| `yolo26-tfjs/` | TF.js 结构复刻 | 本项目内部（AGPL-3.0） | 0.1 MB | 23 | YOLO26 结构来源，已接入训练页并补全训练/推理 |
| `ultralytics-main/` | 上游检测框架 | Ultralytics（AGPL-3.0） | 12.6 MB | 1 107 | YOLO26 配置与模块定义来源 |
| `Paddle.js-release-v2.2.5/` | 浏览器推理框架 | PaddlePaddle/Paddle.js（Apache-2.0） | 42.1 MB | 672 | 浏览器端推理运行时参考（未接入） |
| `netron-main/` | 模型可视化 | lutzroeder/netron 9.4.0（MIT） | 30.8 MB | 277 | `ModelViewer/` 查看器子集的同步来源 |
| `solid-glass-main/` | UI 设计系统 | deeplethe/solid-glass（MIT） | 2.8 MB | 771 | 工作台玻璃拟态视觉语言 |
| `liquid-glass-style/` | UI 素材 | 液态玻璃风格参考 | 31.2 MB | 59 | 界面材质与动效参考（未直接引用） |
| `craft-anything-main/` | 独立桌面应用 | storytold/craft-anything（MIT OR Apache-2.0） | 29.4 MB | 1 534 | AI 辅助软件分析/重建的工程结构参考 |
| `cognex-vidi-icons/` | 图标素材 | Cognex ViDi Training UI（专有） | 0.4 MB | 55 | 图标与交互素材的视觉参考 |
| `patchcore-inspection-main/` | PyTorch 算法上游 | Amazon Research PatchCore（Apache-2.0） | 0.3 MB | 40 | PatchCore 训练/推理与 MVTec 评估基线 |
| `patchcore-tfjs/` | TF.js 移植 | 本项目内部（Apache-2.0） | 0.2 MB | 23 | PatchCore 建库/推理/热图/评估的浏览器与 Node 实现（未接入） |
| `lora-finetune-tfjs/` | TF.js 微调工具 | 本项目内部（MIT） | 0.1 MB | 16 | LoRA / DoRA / VeRA / LoRA+ / mLoRA 微调与合并导出（未接入主工程） |

总体积约 **560 MB**（以上均为不含 `node_modules/` 的源码体积）。`sift-tfjs` 本地安装的 `node_modules/` 约 272 MB、其它 TF.js 工程也各自带有依赖目录，均已被根 `.gitignore` 忽略。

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

## 2. nanodet-plus-tfjs — 织带缺陷 OK/NG 分类复刻（历史）

分类阶段的 TF.js 工程，训练走「Node 编排 + Puppeteer 打开可见 Chrome + WebGPU」路线，不依赖 `@tensorflow/tfjs-node` 原生绑定。该目录及其分类产物已从当前 `reference/` 移除，**本节仅保留历史说明**；其浏览器 WebGPU 训练思路被后续浏览器内训练方案沿用，主工程 `TrainingWeb` 现已直接在页面内训练。

- 原许可证：MIT（`package.json`）
- 原报告结果：验证集最佳 84.6%，全数据集 84.1%（OK 22/29、NG 31/34）
- 注意：原配置引用的数据集 `../2806-P1-织带缺陷_2612071658` 未随仓库提供，已无法按原样复现。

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
- 与主工程关系：**已接入**。`TrainingWeb/nanosam/` 为其完整副本（`src/`、`scripts/`、Node 入口与浏览器 Demo），训练页 `?task=segment` 提供「NanoSAM 提示式分割工作台」卡片与弹层（`TrainingWeb/js/nanosam-panel.js`）；页面复用 `TrainingWeb/models/nanosam/` 的 `manifest.json` + `weights.bin`，支持上传本地图片、点/框提示、导出标注，并在 WebGPU 设备丢失时回退 WebGL/CPU。
- 注意：追求与 PyTorch 一致时踩到的几个坑（stride=2 的补边语义、`attention_biases` 实际未生效、`ConvTranspose2d` 的 bias、NHWC 展平顺序、`tf.tidy` 回收缓存的权重）都写在 README 里，改结构前建议先读。

## 9. sift-tfjs — SIFT 特征提取与匹配

用 TensorFlow.js（WebGL/WebGPU）实现的 SIFT，对照 `docs/SIFT参考代码.md` 的 CUDA 版本，包含高斯金字塔、关键点定位、方向分配、描述子、Lowe 比率匹配、图像相似度与 BoVW 词袋。

- 目录：[sift-tfjs/](sift-tfjs/)，MIT
- 入口：
  - [README.md](sift-tfjs/README.md)：算法流程、与 CUDA 参考的对应关系
  - [src/sift.js](sift-tfjs/src/sift.js)、[src/gaussian.js](sift-tfjs/src/gaussian.js)：金字塔与特征
  - [src/matcher.js](sift-tfjs/src/matcher.js)、[src/bovw.js](sift-tfjs/src/bovw.js)：匹配与词袋
  - [demo/node-demo.js](sift-tfjs/demo/node-demo.js)、`index.html`：Node 与浏览器示例
- 与主工程关系：**已接入**。`TrainingWeb/sift/` 完整复制其实现，并在 `TrainingWeb/js/locate-tools.js` 中统一为定位页弹层（提取、匹配、相似度、模板缓存评估、BoVW、匹配定位框、分类器导入导出）。
- 注意：`node_modules/` 约 272 MB，已被忽略；安装依赖后可直接 `npm run demo:node`。

## 10. dedodev2_tfjs — DeDoDe v2 关键点检测

DeDoDe v2 关键点检测器的 TF.js 实现，含前向、目标生成、NMS、损失、训练循环与推理，使用 U-Net 结构输出关键点概率图。

- 目录：[dedodev2_tfjs/](dedodev2_tfjs/)，MIT
- 入口：
  - [README.md](dedodev2_tfjs/README.md)：结构、训练与验证说明
  - [src/detector.js](dedodev2_tfjs/src/detector.js)、[src/inference.js](dedodev2_tfjs/src/inference.js)
  - [src/targets.js](dedodev2_tfjs/src/targets.js)、[src/losses.js](dedodev2_tfjs/src/losses.js)、[src/train.js](dedodev2_tfjs/src/train.js)
  - [demo/train-smoke.js](dedodev2_tfjs/demo/train-smoke.js)：20 步训练冒烟
- 与主工程关系：**已接入**。`TrainingWeb/dedode/` 完整复制其实现，定位页提供「DeDoDe v2 特征定位」弹层，支持概率热力图、训练冒烟与模型 JSON 导入导出。

## 11. yolo26-tfjs — YOLO26 结构复刻与训练移植

按 `ultralytics-main` 的 `cfg/models/26/yolo26.yaml` 与 `nn/modules` 逐模块移植的 YOLO26 完整前向结构。原工程不含训练逻辑，权重用 0 初始化；主工程已在此基础上补齐分类/定位/语义分割三套训练与推理。

- 目录：[yolo26-tfjs/](yolo26-tfjs/)，许可证 AGPL-3.0
- 关键文件：[README.md](yolo26-tfjs/README.md)、`src/`、`demo/node-demo.js`、`configs/`（11 份 yaml）
- 上游配置来源：[ultralytics-main/](ultralytics-main/)（AGPL-3.0），`cfg/models/26/` 与 `ultralytics/nn/`
- 与主工程关系：**已接入**。`TrainingWeb/yolo26/` 复制其 `core/ops/block/head/yaml/model`，并：
  - 新增 `src/heads.js`（`Classify`、`SemanticSegment`、`Linear`）与 `src/loss.js`（分类 CE、检测 BCE+CIoU、分割 CE、mAP / mIoU）；
  - 扩展 `parseConfig` 支持 `Classify` / `SemanticSegment`，补齐随机初始化、BatchNorm 训练态与参数导入导出；
  - 训练页分类/定位/分割均提供「YOLO26 训练 / 推理工作台」卡片（`TrainingWeb/js/yolo26-panel.js`），支持数据集管理器、本地目录、内置演示数据、三类推理可视化与模型导出。
- 注意：AGPL-3.0 传染性较强，若要把代码并入产品需先确认合规边界；浏览器训练建议使用 n 尺度、128 输入与较少 epoch。

## 12. Paddle.js-release-v2.2.5 — 浏览器推理框架参考（未接入）

百度 PaddlePaddle 的浏览器运行时，支持 WebGL/WebGPU/WASM，可在浏览器与小程序中加载预训练模型。

- 目录：[Paddle.js-release-v2.2.5/](Paddle.js-release-v2.2.5/)，Apache-2.0
- 与主工程关系：**未接入**。仅用于对比浏览器端算子实现、模型转换与后端调度策略；主工程仍以 TensorFlow.js 为唯一浏览器训练/推理栈。

## 13. netron-main — Netron 9.4.0 模型查看器

神经网络模型可视化工具，支持 ONNX、TFLite、PyTorch、TensorFlow、Keras、TF.js、safetensors 等数十种格式。

- 上游：<https://github.com/lutzroeder/netron>，MIT
- 版本：9.4.0（`package.json`，快照 2026-12-11）
- 关键位置：`source/view.js`、`source/viewer.js`、`source/tfjs.js`、各格式解析器与 `*-metadata.json`
- 与主工程关系：**已接入**。`tools/sync_netron.py` 把 `source/` 的浏览器子集复制到 `ModelViewer/`（排除桌面与服务端文件），并幂等打补丁：
  - 在 `view.js` 注册 `./tfjs`，识别 LayersModel 与 GraphModel；
  - 扩展 `import()` 的模块与元数据清单；
  - 写入 `.netron-version`、`LICENSE-NETRON` 与 `NOTICE.md`。

  `ModelViewer/` 另有项目自有文件 `index.html`、`host.js`、`viewer-main.js`、`tfjs.js`、`i18n.js`，提供 iframe 宿主、错误上报与中文化。服务端通过 `/viewer/*` 提供静态资源，模型管理器用「结构」按钮打开。
- 注意：同步脚本会覆盖 `ModelViewer/` 中同名的 Netron 文件，自有文件不会被覆盖；升级 Netron 后应重跑脚本并做一次 TFJS 模型冒烟。

## 14. solid-glass-main — UI 设计系统

shadcn/ui + Tailwind CSS 4 + React 19 的玻璃拟态组件库，强调「远看是实心、近看有材质」的克制玻璃质感。

- 上游：<https://github.com/deeplethe/solid-glass>，MIT
- 与主工程关系：主工程没有引入 React 组件，只在 [../assets/solid-glass.css](../assets/solid-glass.css)（7.3 KB）中借用其配色、边框、阴影与层次语言；工作台与标注页的视觉基调来源于此。

## 15. craft-anything-main — 独立 AI 逆向工程应用

纯 Rust 实现的桌面应用 / CLI / MCP 服务：通过真实检查工具分析网站、桌面应用、手机应用和游戏，再由编码代理重建并逐项比对。

- 上游：<https://github.com/storytold/craft-anything>，MIT OR Apache-2.0
- 关键位置：`crates/`（L0-L6 分层）、`apps/`、`docs/extending.md`、`AGENTS.md`
- 与主工程关系：**无代码依赖**，仅作为「工具型 AI 应用」的工程结构、分层与自动化接口设计参考。目录内 `AGENTS.md` 是该仓库的代理规则，不适用于本仓库。

## 16. cognex-vidi-icons — Cognex ViDi UI 图标素材

从 Cognex ViDi Training UI 的 WPF 程序集与插件中提取的图标、SVG 与位图资源。

- 内容：
  - `ViDi.NET.Training.UI/resources/`：brain、lab、compare-image、setting、refresh 等界面图标
  - `DynamicDataDisplay/`：曲线图控件图标（截图、适应视图、帮助、保存）
  - `ICSharpCode.AvalonEdit/codecompletion/images/`：代码补全类型图标
  - `plugins/HeatmapSegLabelGenerator.Vplugin`、`plugins/SuakitMigration.Vplugin`：插件信息与示例图
- 与主工程关系：仅作图标风格与交互素材参考，主工程前端**未直接引用**这些文件。
- 注意：来源为 Cognex 商业软件资源，**没有开源许可证**，仅限内部查阅，不要复制进产品、对外分发或提交到公开仓库。

---

## 17. patchcore-tfjs — PatchCore 异常检测的 TensorFlow.js 移植

把 [`patchcore-inspection-main`](patchcore-inspection-main/)（Roth et al. 2021，<https://arxiv.org/abs/2106.08265>）的建库（正常样本特征 + coreset）与推理（patch 最近邻 → 热图）完整移植到 TF.js，主干为 torchvision `wide_resnet50_2` 的等价实现（BatchNorm 折叠）。

- 目录：[patchcore-tfjs/](patchcore-tfjs/)，Apache-2.0；上游：[patchcore-inspection-main/](patchcore-inspection-main/)（Apache-2.0）
- 入口：
  - [README.md](patchcore-tfjs/README.md)：结构映射、参数映射、实测结果与踩坑记录
  - [scripts/convert_weights.py](patchcore-tfjs/scripts/convert_weights.py)：torchvision → `weights.bin` + `manifest.json`（`--verify` 校验拓扑、`--pretrained` 导出 ImageNet 权重）
  - [scripts/export_reference.py](patchcore-tfjs/scripts/export_reference.py)：合成数据集 + 直接调用原仓库数学实现的参考输出
  - [src/patchcore.js](patchcore-tfjs/src/patchcore.js)、[src/backbone.js](patchcore-tfjs/src/backbone.js)、[src/sampler.js](patchcore-tfjs/src/sampler.js)
  - [train.js](patchcore-tfjs/train.js)、[predict.js](patchcore-tfjs/predict.js)、[evaluate.js](patchcore-tfjs/evaluate.js)、[serve-demo.js](patchcore-tfjs/serve-demo.js)
  - [test/parity.js](patchcore-tfjs/test/parity.js)、[test/smoke.js](patchcore-tfjs/test/smoke.js)
- 对齐结果：预处理 `2.4e-7`、layer2 `7.5e-8`、layer3 `3.9e-8`、patch 特征 `7.7e-7`、patch 分数 `5.5e-7`、图像分数 `4.5e-7`、异常图 `3.4e-7`（tiny 主干，64×64）。
- 与主工程关系：**未接入**。主工程 `TrainingWeb/` 目前没有无监督异常检测模块，本工程作为后续「PatchCore 异常检测工作台」的算法与权重来源。
- 注意：Node 纯 CPU 只适合小图/小主干，真实 224×224 + Wide-ResNet50-2 建议走浏览器 WebGPU 或 `@tensorflow/tfjs-node`；`greedy` 采样需要 N×N 距离矩阵，实现上限 `N ≤ 20000`。

---

## 18. lora-finetune-tfjs — LoRA / mLoRA 低秩微调

- 目录：[lora-finetune-tfjs/](lora-finetune-tfjs/)，MIT；算法参考：[sam3_lora-main/](sam3_lora-main/)（SAM License）、[sam3-detr-lora-main/](sam3-detr-lora-main/)（Apache-2.0）、[mLoRA-main/](mLoRA-main/)（Apache-2.0）
- 变体：`lora`（uniform / kaiming_normal 初始化、输入 dropout、rsLoRA）、`dora`（幅值分解）、`vera`（冻结随机基 + 缩放向量）、`loraplus`（A/B 分组学习率）、`mlora`（多专家门控）
- 方案文档：[docs/LoRA与mLoRA模型微调实施方案.md](../docs/LoRA与mLoRA模型微调实施方案.md)
- 内容：
  - [src/lora.js](lora-finetune-tfjs/src/lora.js)：`LoRALinear` / `LoRAConv2D` / `MLoRALinear` 自定义层（B 零初始化；lora/dora/vera 三变体）
  - [src/wrap.js](lora-finetune-tfjs/src/wrap.js)：`chain`（单链逐层注入，可精确合并）/ `head`（冻结任意基座，低秩瓶颈头）
  - [src/adapter.js](lora-finetune-tfjs/src/adapter.js)：适配器读写、静态门控、合并导出普通模型
  - [src/trainer.js](lora-finetune-tfjs/src/trainer.js)：Adam + warmup·cosine + 梯度裁剪 + 断点续训
  - [train.js](lora-finetune-tfjs/train.js)、[eval.js](lora-finetune-tfjs/eval.js)、[merge.js](lora-finetune-tfjs/merge.js)
  - [test/smoke.js](lora-finetune-tfjs/test/smoke.js)、[test/merge-parity.js](lora-finetune-tfjs/test/merge-parity.js)
- 与主工程关系：**未接入**。计划作为 `TrainingWeb` 的「LoRA 微调」页签与产线适配器下发的算法底座（见方案文档 P2/P3）。
- 注意：`tf.topk` 无梯度，Top-k 门控改为 JS 侧求掩码；`chain` 只支持单链模型，分支结构需用 `head`。

---

## 与主工程的对应关系

| 主工程文件 | 参考来源 | 说明 |
| --- | --- | --- |
| `TrainingWeb/js/nanodet-lib.js` | `nanodet-plus-tfjs_2612101031/.../browser/nanodet-browser.js` | 文件大小一致，直接移植的构建器 |
| `TrainingWeb/js/model-nanodet.js` | 同上 `src/nanodet.js`、`detectLoss.js`、`detectUtil.js` | 训练循环、EMA、动态分配与导出为后续补齐 |
| `TrainingWeb/js/model-vit.js` | `vit-mnist-tfjs_2612111155/.../src/vit-model.js` | ViT 结构与训练策略移植并扩展 |
| `TrainingWeb/sift/` | `sift-tfjs/` | 完整副本，定位页弹层工具 |
| `TrainingWeb/dedode/` | `dedodev2_tfjs/` | 完整副本，定位页弹层工具 |
| `TrainingWeb/nanosam/` | `nanosam-tfjs/` | 完整副本，分割页弹层工具 |
| `TrainingWeb/yolo26/` | `yolo26-tfjs/` | 完整副本 + 分类/分割头与训练/推理实现 |
| `TrainingWeb/models/nanosam/` | `nanosam-tfjs/models/` | 复用转换后的 `manifest.json` + `weights.bin` |
| `ModelViewer/`、`tools/sync_netron.py` | `netron-main/source/` | 浏览器子集 + 补丁，模型结构查看器 |
| `TrainingWeb/vendor/tfjs/*.js` | npm 发行版（非 `tfjs-master` 源码） | 离线运行所需的压缩构建 |
| `assets/solid-glass.css` | `solid-glass-main/` | 仅借用视觉语言，未引入 React 组件 |
| `TrainingWeb/js/model-detect.js`、`model-segment.js` | 无直接上游 | 本项目自研的轻量网格检测与 U-Net-lite |
| 尚未接入 | `patchcore-tfjs/` | 无监督异常检测（PatchCore）候选实现，接入方式与 `TrainingWeb/nanosam/` 相同 |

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
| `sift-tfjs` | MIT | 保留版权声明 |
| `dedodev2_tfjs` | MIT | 保留版权声明；算法概念源自 DeDoDe（MIT） |
| `yolo26-tfjs`、`ultralytics-main` | AGPL-3.0 | 传染性许可证，禁止直接并入闭源产品 |
| `Paddle.js-release-v2.2.5` | Apache-2.0 | 保留版权与 NOTICE |
| `netron-main`、`ModelViewer` | MIT | 保留 `LICENSE-NETRON` 与 `NOTICE.md` |
| `solid-glass-main` | MIT | 保留版权声明 |
| `liquid-glass-style` | 未标注 | 仅作视觉参考，未复制进产品 |
| `craft-anything-main` | MIT OR Apache-2.0 | 二选一，保留对应声明 |
| `cognex-vidi-icons` | 专有，无许可证 | 禁止外发与产品内使用 |

## 体积与版本库维护

- `sift-tfjs` 的 `node_modules/` 约 272 MB，其余 TF.js 工程也各带依赖目录，均已被根 [.gitignore](../.gitignore) 的 `node_modules/` 规则忽略，不会入库。
- `nanosam-tfjs` 入库约 37.4 MB 的 `models/weights.bin`（转换产物，可用 `scripts/convert_weights.py` 重建）与约 70 MB 的 PyTorch 参考输出；调试用的 `models/reference/dbg*_*.f32` 已在本地 `.gitignore` 中排除。主工程 `TrainingWeb/models/nanosam/` 复用同一份 `manifest.json` + `weights.bin`，不重复入库。
- `sift-tfjs`、`dedodev2_tfjs`、`yolo26-tfjs` 为纯源码（各约 0.1 MB），适合直接随仓库保存。
- `ModelViewer/` 是 `netron-main/source/` 的浏览器子集（约 30 MB），已随主工程入库并纳入 PyInstaller 打包；`reference/netron-main/` 保留完整快照用于重同步。
- `reference/` 下已有约 **19 513** 个文件被主仓库跟踪；新增大型源码快照会显著增大仓库体积，导入前建议先确认是否只保留关键子目录。
- `nanodet-plus-tfjs_2612101031/nanodet-plus-tfjs` 与 `vit-mnist-tfjs_2612111155/vit-mnist-tfjs` 内含独立 `.git` 目录（前者约 84 MB），主仓库不会跟踪其历史；如需更新，按原仓库方式拉取后整体替换快照。
- 当前 `reference/.gitignore` 为空文件，没有实际忽略规则；如希望参考工程完全不入库，需要在此补充规则（会与现有已跟踪文件冲突，需先 `git rm --cached`）。
- 带时间戳的快照目录保留原样，便于回溯「主工程移植时对应的是哪一版」。

## 已知问题与待办

- `nanodet-plus-tfjs_2612101031` 与 `vit-mnist-tfjs_2612111155` 的训练配置都指向仓库外数据集（`2806-P1-*`、`vit-mnist/mnist`），脱离原开发机无法直接复现训练。
- `nanodet-plus-tfjs_2612101031` 的 `README.md` 未随检测改造更新，仍描述 OK/NG 分类，阅读时以 `config.js` 与源码为准。
- 该快照内存在大量 `diag-*`、`train-*.log` 与 `.bak` 文件，属于调试痕迹；如需精简可单独整理，不影响主工程。
- `sift-tfjs`、`dedodev2_tfjs` 已完整接入训练页，但主工程内是副本；上游修复后需要手工重新同步或补一份同步脚本。
- `yolo26-tfjs`、`ultralytics-main` 为 AGPL-3.0；YOLO26 已接入训练页，但仅作内部验证，禁止直接并入闭源产品。
- `Paddle.js-release-v2.2.5` 为浏览器推理框架快照，尚未接入，后续若引入需评估包体与后端兼容性。
- `ModelViewer/` 由 `tools/sync_netron.py` 生成，升级 Netron 后需重跑脚本并对 TFJS LayersModel / GraphModel 各做一次冒烟。
- `cognex-vidi-icons` 存在许可证风险，不应复制到产品资源或公开仓库。
- `huggingface-docs`、`tfjs-master` 为上游 main 分支快照，版本会随时间漂移；引用具体行为时以快照内源码为准。
