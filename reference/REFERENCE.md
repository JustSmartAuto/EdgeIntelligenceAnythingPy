# reference 参考资源索引

本目录存放主工程用到的**上游源码、算法移植来源、文档快照与 UI 素材**，用于对照实现、排查算法细节和后续扩展。所有内容均为只读参考，**不参与 EdgeIntelligenceStudio 的运行时与打包**。

- 整理时间：2026-12-11；最近更新：2026-12-27（新增启发式学习 Heuristic Learning 文章快照、`learning-beyond-gradients` 上游工程与 `heuristic-learning-tfjs/` TFJS 代码即策略 MNIST 实现；此前补充 rembg 的 TF.js 复刻、MTT S80 eGPU 驱动研究、PatchCore、LoRA/mLoRA、JEPA 等工程）
- 主工程：`../src/edgeintel_dataset_service`、`../TrainingWeb`
- 目录约定：同一工程的带时间戳快照命名为 `_YYMMDDHHMM`（如 `vit-mnist-tfjs_2612111155`）

## 快速总览

| 目录 | 类型 | 上游 / 版本 | 体积 | 文件数 | 在主工程中的用途 |
| --- | --- | --- | ---: | ---: | --- |
| `nanodet-plus/` | PyTorch 检测器 | RangiLyu/nanodet（main，Apache-2.0） | 3 MB | 243 | NanoDet-Plus 算法与配置基线 |
| `nanodet-plus-tfjs_2612101031/` | TF.js 检测开发快照 | 本项目内部（MIT） | 36 MB | 204 | 检测头/损失/分配器的直接移植来源 |
| `vit-mnist-tfjs_2612111155/` | TF.js 复刻 | 本项目内部（MIT） | 8 MB | 18 | ViT 分类模型与训练策略的来源 |
| `tfjs-master/` | TF.js 源码 | tensorflow/tfjs（Apache-2.0） | 47 MB | 3 561 | WebGL / WebGPU 后端实现参考 |
| `huggingface-docs/` | 算法库源码 | Transformers / Diffusers / timm / Kernels | 189 MB | 11 155 | PyTorch 侧模型与算子参考 |
| `nvidia-docs/` | 边缘部署参考 | NVIDIA-AI-IOT/nanosam（Apache-2.0） | 47 MB | 72 | Jetson + TensorRT 实时分割方案 |
| `nanosam-tfjs/` | TF.js 移植 | 本项目内部（Apache-2.0，权重源自 MobileSAM） | 116 MB | 44 | NanoSAM/MobileSAM 提示式分割的浏览器端实现 |
| `sift-tfjs/` | TF.js 移植 | 本项目内部（MIT） | 1 MB | 11 | SIFT 特征提取/匹配/BoVW 的来源 |
| `dedodev2_tfjs/` | TF.js 移植 | 本项目内部（MIT） | 1 MB | 14 | DeDoDe v2 关键点检测与训练的来源 |
| `yolo26-tfjs/` | TF.js 结构复刻 | 本项目内部（AGPL-3.0） | 1 MB | 23 | YOLO26 结构来源，已接入训练页并补全训练/推理 |
| `ultralytics-main/` | 上游检测框架 | Ultralytics（AGPL-3.0） | 16 MB | 1 105 | YOLO26 配置与模块定义来源 |
| `Paddle.js-release-v2.2.5/` | 浏览器推理框架 | PaddlePaddle/Paddle.js（Apache-2.0） | 44 MB | 672 | 浏览器端推理运行时参考（未接入） |
| `netron-main/` | 模型可视化 | lutzroeder/netron 9.4.0（MIT） | 32 MB | 277 | `ModelViewer/` 查看器子集的同步来源 |
| `solid-glass-main/` | UI 设计系统 | deeplethe/solid-glass（MIT） | 5 MB | 771 | 工作台玻璃拟态视觉语言 |
| `liquid-glass-style/` | UI 素材 | 液态玻璃风格参考 | 32 MB | 59 | 界面材质与动效参考（未直接引用） |
| `craft-anything-main/` | 独立桌面应用 | storytold/craft-anything（MIT OR Apache-2.0） | 33 MB | 1 534 | AI 辅助软件分析/重建的工程结构参考 |
| `cognex-vidi-icons/` | 图标素材 | Cognex ViDi Training UI（专有） | 1 MB | 55 | 图标与交互素材的视觉参考 |
| `patchcore-inspection-main/` | PyTorch 算法上游 | Amazon Research PatchCore（Apache-2.0） | 3 MB | 406 | PatchCore 训练/推理与 MVTec 评估基线 |
| `patchcore-tfjs/` | TF.js 移植 | 本项目内部（Apache-2.0） | 27 MB | 176 | PatchCore 建库/推理/热图/评估；已用于 `TrainingWeb/patchcore/` 与 `tools/patchcore-browser` |
| `jepa-mnist-tfjs/` | TF.js 复刻 | 本项目内部（MIT） | 8 MB | 26 | JEPA 自监督预训练 + 线性探测（未接入主工程） |
| `lora-finetune-tfjs/` | TF.js 微调工具 | 本项目内部（MIT） | 1 MB | 48 | LoRA / DoRA / VeRA / LoRA+ / mLoRA 微调与合并导出（未接入主工程） |
| `mLoRA-main/` | 上游微调框架 | TUDB-Labs/mLoRA（Apache-2.0） | 4 MB | 158 | 多 LoRA 变体算法与初始化基线 |
| `minimind-o-master/` | 上游全模态模型 | jingyaogong/minimind-o（Apache-2.0） | 6 MB | 79 | MiniMind-O Thinker–Talker 结构、训练与权重来源 |
| `minimind-o-tfjs/` | TF.js 移植 | 本项目内部（Apache-2.0） | 23 MB | 52 | 文/音/图三模态训练与流式生成（未接入主工程） |
| `progressive-dynamic-graph-image-segmentation-tfjs/` | TF.js 论文复现 | 论文 DOI `10.13203/j.whugis20220070`（未标注许可证） | 1 MB | 8 | 渐进式动态图轮廓分割演示（独立页面） |
| `sam3_lora-main/` | PyTorch 微调工程 | Sompote/SAM3_LoRA（README 标注 Apache-2.0，未附 LICENSE） | 37 MB | 256 | SAM3 LoRA 微调、提示判别与评估流程参考 |
| `sam3-detr-lora-main/` | PyTorch 微调/蒸馏工程 | SAM3 模块化 + DETR LoRA（SAM License） | 104 MB | 732 | SAM3 模块化、道路标线 LoRA 与轻量蒸馏实验参考 |
| `rembg-tfjs/` | TF.js 复刻 | rembg（MIT）+ U2Net 权重 | 1.8 MB | 25 | 去背景推理链路的浏览器端复刻，未接入主工程 |
| `mtt-s80-egpu/` | 硬件逆向 / 驱动研究 | 本项目内部（未标注许可证） | 0.2 MB | 22 | USB4 eGPU 的 PCI 枚举、bring-up 与 didriver64 逆向复现（未接入主工程） |
| `learning-beyond-gradients-HL_2612271532/` | 启发式学习文章与代码快照 | Trinkle23897/learning-beyond-gradients + 一定要配温开水博客文章 | 68 MB | 131 | Heuristic Learning 设计逻辑、代码即策略与审计式实验账本参考；整理文档见 `docs/启发式学习Heuristic_Learning完整整理.md` |
| `heuristic-learning-tfjs/` | HL × TFJS 代码即策略工程 | 本项目内部（基于上述 HL Benchmark 设计） | 0.2 MB | 16 | MNIST 启发式学习/推理（无神经网络与梯度），dev 93.53%、全量 audit 92.54%，含 append-only 账本与固定 seed 回归测试 |

总体积约 **810 MB**（以上为不含 `node_modules/` 与 `.git/` 的磁盘占用，含本地权重与构建产物）。`sift-tfjs` 的 `node_modules/` 约 272 MB、`patchcore-tfjs/` 约 302 MB、`minimind-o-tfjs/` 约 1.7 GB，其它 TF.js 工程也各自带有依赖目录，均已被根 `.gitignore` 与各工程自身的 `.gitignore` 忽略。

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
- 与主工程关系：**已用于训练页与离线工具**。`TrainingWeb/patchcore/` 直接复用本工程页面（模型与 Grid 数据放在工具目录内），在训练页以弹层/新窗口打开；`tools/patchcore-browser` 仍把同一套资源打包成单文件 EXE（WebView2 外壳）用于单机分发。
- `deploy/`：另有 patchcore.org 浏览器版（Rust/WASM + MobileNetV4，`downloads/` 约 21 MB 权重与清单）与 `lab.siyuanchen.org/anomaly` 静态镜像，仅作部署与页面参考，不参与主工程构建。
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

## 19. jepa-mnist-tfjs — JEPA 自监督预训练与线性探测

JEPA（Joint Embedding Predictive Architecture）在 MNIST 上的完整 TF.js 实现：Context/Target 双 ViT 编码器 + 浅层 Predictor，按 I-JEPA 方式做掩码块预测，预训练后用冻结表征做线性探测。

- 目录：[jepa-mnist-tfjs/](jepa-mnist-tfjs/)，MIT；理论背景：[docs/jepa-theory-to-practice-zhihu.md](../docs/jepa-theory-to-practice-zhihu.md)
- 结构：28×28 / patch 7 → 16 tokens，embed 64、6 层 Transformer、4 头；Predictor 2 层同宽；EMA 目标编码器 τ=0.996，可选 SIGReg 正态性正则
- 入口：
  - [src/jepa-model.js](jepa-mnist-tfjs/src/jepa-model.js)：UMD 模型库（浏览器 + Node 共用）
  - [browser/train-browser.js](jepa-mnist-tfjs/browser/train-browser.js)：浏览器内预训练 + EMA + 线性探测 + 导出
  - [train-webgpu.js](jepa-mnist-tfjs/train-webgpu.js)：Puppeteer 编排浏览器 WebGPU 训练
  - [predict.js](jepa-mnist-tfjs/predict.js)、[smoke-node.js](jepa-mnist-tfjs/smoke-node.js)：Node CPU 评估与一步冒烟
- 数据：优先读取仓库内 `tests/mnist/` 的真实 IDX，缺失时回退 `src/synthetic.js` 的 5×7 点阵合成数字
- 与主工程关系：**未接入**。仅作为自监督预训练与表征评估方案的参考实现。

## 20. progressive-dynamic-graph-image-segmentation-tfjs — 渐进动态图分割复现

按论文《利用渐进式动态图进行图像分割》（武汉大学学报，DOI `10.13203/j.whugis20220070`）复现的基于轮廓分割流程：八边形初始化 → 固定拓扑轮廓图 → 8 层上下文传播 → 融合块与预测头 → 迭代变形，损失为轮廓点对平滑 L1。

- 目录：[progressive-dynamic-graph-image-segmentation-tfjs/](progressive-dynamic-graph-image-segmentation-tfjs/)，**未标注许可证**
- 入口：
  - [index.html](progressive-dynamic-graph-image-segmentation-tfjs/index.html)：图片选择、框选、训练、迭代可视化与损失曲线
  - [js/pdg-core.js](progressive-dynamic-graph-image-segmentation-tfjs/js/pdg-core.js)：算法核心（浏览器与 Node 共用）
  - [test/smoke-test.js](progressive-dynamic-graph-image-segmentation-tfjs/test/smoke-test.js)：Node CPU 回归测试
  - [tools/prepare_test_input.py](progressive-dynamic-graph-image-segmentation-tfjs/tools/prepare_test_input.py)：AVIF → RGB 原始字节
- 实现要点：用 `oneHot` 双线性权重 + `matMul` 替代无梯度的 `CropAndResize`/`GatherNd`；无标注数据时用边缘能量场生成目标轮廓点
- 与主工程关系：**未接入**。以 `python -m http.server` 打开独立页面即可运行，算法说明见 [docs/利用渐进式动态图进行图像分割.md](../docs/利用渐进式动态图进行图像分割.md)。

## 21. MiniMind-O — 全模态模型与 TF.js 移植

[jingyaogong/minimind-o](https://github.com/jingyaogong/minimind-o) 的 Thinker–Talker 全模态模型（单一权重支持文/音/图输入与文本 + 流式语音输出），本目录同时保留上游工程与 TF.js 完整移植。

- 上游：[minimind-o-master/](minimind-o-master/)，Apache-2.0；移植：[minimind-o-tfjs/](minimind-o-tfjs/)，Apache-2.0
- 移植范围：Thinker 主干（GQA + RoPE + QK-Norm + SwiGLU，可选 MoE）、Talker（4 层 + 8 codebook MTP 音频头）、模态投影、从 0 实现的 ByteLevel BPE 分词器、9 路数据管线、双损失训练、流式生成与 KV cache
- 入口：
  - [src/model.js](minimind-o-tfjs/src/model.js)、[src/trainer.js](minimind-o-tfjs/src/trainer.js)、[src/generate.js](minimind-o-tfjs/src/generate.js)
  - [scripts/convert_weights.py](minimind-o-tfjs/scripts/convert_weights.py)、[scripts/build_browser.js](minimind-o-tfjs/scripts/build_browser.js)
  - [test/parity.js](minimind-o-tfjs/test/parity.js)、[test/tokenizer-parity.js](minimind-o-tfjs/test/tokenizer-parity.js)、[test/smoke.js](minimind-o-tfjs/test/smoke.js)
- 对齐结果：前向 29/29 项通过（max\|Δ\| ≤ `7.2e-7`）、分词 11/11 一致、权重存取往返误差 `0`、3 步 SFT 损失正常下降
- 与主工程关系：**未接入**。SenseVoice / SigLIP2 / Mimi / CAMPPlus 按原工程约定作为外部冻结编码器，工程只处理投影、主干与生成；`node_modules/` 约 1.7 GB、权重与训练产物均被本地 `.gitignore` 排除。

## 22. SAM3 LoRA 三件套 — SAM3 微调、蒸馏与多 LoRA 框架

`lora-finetune-tfjs` 的算法与训练策略来源于以下三个 PyTorch 工程，均只读参考、不参与主工程运行：

- [sam3_lora-main/](sam3_lora-main/)：SAM3 的 LoRA 微调工程，支持 COCO / ODVG 两种数据格式与按描述的文本提示，包含跨类硬负样本、mAP / cgF1 / 像素级指标、碎片合并与 LoRA 权重合并；README 标注 Apache-2.0，仓库内**未附 LICENSE 文件**，模型权重仍遵循 SAM License。
- [sam3-detr-lora-main/](sam3-detr-lora-main/)：SAM3 模块化拆分 + 道路标线 DETR LoRA 微调 + EfficientViT/TinyViT 蒸馏 + P12 轻量部署实验，附《SAM3 微调与轻量蒸馏最佳实践》；许可证为 **SAM License**。
- [mLoRA-main/](mLoRA-main/)：TUDB-Labs 的多 LoRA 并行微调框架（共享基座、流水线并行），提供 LoRA / DoRA / VeRA / LoRA+ 等变体与 `kaiming_normal` 初始化基线；Apache-2.0。
- 与主工程关系：`lora-finetune-tfjs` 的变体算法对齐 `mLoRA-main` 的模块实现，方案见 [docs/LoRA与mLoRA模型微调实施方案.md](../docs/LoRA与mLoRA模型微调实施方案.md)；三个工程本身**未接入**主工程。

---

## 23. mtt-s80-egpu — USB4 显卡坞的纯 Python 驱动研究

来源为本机 `Downloads/项目源码/MTT-eGPU`（2026-12-23 ~ 24 实机联调产物），属本项目内部研究代码，不是上游开源工程，与视觉训练链路无关，仅作硬件逆向与底层驱动方法参考。

- 目标：不使用原厂驱动栈，用纯 Python 3 标准库（ctypes/struct，无第三方依赖）驱动 USB4 显卡坞内的 MTT S80。
- 目录：
  - [mtt_egpu/](mtt-s80-egpu/mtt_egpu/)：PCI 机制一配置空间、BAR/能力链解码、SetupAPI 用户态枚举、bring-up、热插拔监控、仿真后端。
  - [test_selftest.py](mtt-s80-egpu/test_selftest.py)：25 项离线自测，不依赖硬件。
  - [didriver64_repro/](mtt-s80-egpu/didriver64_repro/)：`didriver64.sys` 端口 I/O 行为的 1:1 复现（模拟器 + 真实驱动客户端），内置 15 项自测。
  - [docs/USB4_eGPU_实机联调记录.md](mtt-s80-egpu/docs/USB4_eGPU_实机联调记录.md)：Win10/Win11 USB4 栈差异、0x577 代码完整性拒绝与测试签名路径。
  - `drivers/signed/didriver64.sys`（18 KB 厂商原版副本）与 `drivers/testcert/*.cer`：保留用于复现驱动加载链路。
- 整理时排除：`drivers/wu_intel/`（约 203 MB 的 Intel Windows Update 驱动负载）、`drivers/usb4/`（微软 USB4 驱动，1.9 MB）、`drivers/testcert/*.pfx`（测试证书私钥）、外层 zip 与 Thunderbolt 驱动安装包、`__pycache__`。
- 已脱敏：`_dbg_enum.py`、`_dbg_res.py` 中的个人工作路径改为当前目录占位；全目录扫描确认无邮箱、个人用户名与内网地址残留。
- 整理后验证：`python test_selftest.py` 25/25、`python didriver64_repro/didriver64.py` 15/15 通过。
- 能力边界：仅完成 PCIe 层（枚举、识别、BAR、链路、bring-up、热插拔），**未实现 GPU 命令提交**，3x3 矩阵计算未在 S80 上真实执行；结论见 [docs/MTT_S80_eGPU任务总结_20261223_24.md](../docs/MTT_S80_eGPU任务总结_20261223_24.md)。

---

## 24. rembg-tfjs — 去背景流程的 TF.js 复刻

上游为 `rembg-main`（[danielgatis/rembg](https://github.com/danielgatis/rembg)，MIT），Python 侧用 onnxruntime + pymatting。本目录把其中的 U2Net 推理链路整体搬到 TensorFlow.js：ONNX 图与权重转换一次，之后在浏览器或 Node 里纯前端执行，不需要 onnxruntime。

- 上游参考：[rembg-main 源码](https://github.com/danielgatis/rembg)（本地未随仓库保留，仅保留转换器与复刻实现）
- 入口：
  - [tools/convert_onnx.py](rembg-tfjs/tools/convert_onnx.py)：ONNX → `graph.json` + `weights.bin` + `manifest.json`
  - [src/graph.js](rembg-tfjs/src/graph.js)：ONNX 子集执行器（Conv/Relu/Sigmoid/Add/Concat/MaxPool/Resize，NHWC，按引用计数释放中间张量）
  - [src/preprocess.js](rembg-tfjs/src/preprocess.js)：Pillow 兼容的 Lanczos3 缩放 + rembg 的 LUT 归一化
  - [src/session.js](rembg-tfjs/src/session.js)、[src/cutout.js](rembg-tfjs/src/cutout.js)：对标 `U2netSession.predict` 与 `bg.remove`
  - [demo/index.html](rembg-tfjs/demo/index.html)：拖拽图片即可运行的浏览器演示
- 转换结果：1055 个节点里 684 个是 Resize 的形状脚手架，求值后丢弃，保留 371 个计算节点；38 个 Resize 的目标尺寸全部按脚手架实算（不能一律当成 2 倍上采样）。
- 两个关键坑：tfjs `resizeBilinear` 的 `halfPixelCenters` 默认 `false`，与 PyTorch 的 `pytorch_half_pixel` 差半个像素，逐层累积会让掩膜 IoU 掉到 0.81；Pillow 的 Lanczos 每趟都截断回 8 bit，复刻时必须同样处理，否则高对比边缘差 20 级。
- 数值对齐（夹具 `examples/girl-1.jpg` → 240x180）：模型输出 max\|Δ\| `1.48e-4`，最终掩膜超差像素 0.000%，与 rembg 逐像素 max\|Δ\| 1；15 项单元测试与数值对齐测试全部通过。
- 能力边界：alpha matting / decontaminate / ViTMatte 未实现（依赖稀疏线性求解）；Node 侧只支持 8 bit PNG，EXIF 方向与 ICC 未处理；仅验证 u2net，BiRefNet/BRIA/SAM 等未适配。
- 性能：Node CPU 后端约 207 s/张（320x320），仅用于数值验证，实际使用需 WebGL/WebGPU。
- 与主工程关系：**未接入**。`models/*/weights.bin`（168 MB）与 `out/` 已在本地 `.gitignore` 排除，仓库只保留转换器、复刻代码与 1.7 MB 测试夹具。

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
| `TrainingWeb/patchcore/` | `patchcore-tfjs/`（`src/`、`vendor/`、内置模型与 Grid 数据） | 训练页弹层/新窗口，完整建库、检测、评估与热图 |
| `tools/patchcore-browser/` | `TrainingWeb/patchcore/` 同一套站点资源 | 单文件 EXE：WebView2 外壳，用于单机分发 |
| `src/edgeintel_dataset_service/sam3_service.py`、`static/sam3.html` | `tools/sam3-onnx-browser/` 的预处理/解码/多边形/导出逻辑 | 标注页「SAM3 智能分割」弹层，Python ONNX CPU 推理 |
| `tools/sam3-onnx-browser/` | `pretrain_models/sam3_onnx/onnx/`（sam3-tracker Q4F16） | 单文件 EXE：WPF + ONNX Runtime，不依赖 `reference/` |
| 尚未接入 | `lora-finetune-tfjs/` | LoRA/mLoRA 微调，计划作为 `TrainingWeb` 页签与适配器下发底座 |
| 尚未接入 | `jepa-mnist-tfjs/` | 自监督预训练 + 线性探测参考 |
| 尚未接入 | `minimind-o-tfjs/` | 全模态训练与流式生成参考 |
| 尚未接入 | `progressive-dynamic-graph-image-segmentation-tfjs/` | 独立演示页，不进入训练/推理主链路 |
| 尚未接入 | `sam3_lora-main/`、`sam3-detr-lora-main/`、`mLoRA-main/` | 仅作算法变体、训练策略与蒸馏方案参考 |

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
| `patchcore-inspection-main` | Apache-2.0 | 保留版权与 NOTICE；`images/` 含 MVTec 示例图 |
| `patchcore-tfjs` | Apache-2.0 | `deploy/` 内 patchcore.org 页面与 MobileNetV4 权重另有 CC BY-NC-SA 4.0 / 模型许可证 |
| `jepa-mnist-tfjs` | MIT | 保留版权声明 |
| `lora-finetune-tfjs` | MIT | 保留版权声明 |
| `mLoRA-main` | Apache-2.0 | 保留版权与 NOTICE |
| `minimind-o-master`、`minimind-o-tfjs` | Apache-2.0 | 外部编码器（SenseVoice / SigLIP2 / Mimi / CAMPPlus）另按各自许可证 |
| `progressive-dynamic-graph-image-segmentation-tfjs` | 未标注 | 仅内部参考，论文与插图版权归原作者 |
| `sam3_lora-main` | README 标注 Apache-2.0，未附 LICENSE | 权重遵循 SAM License，再分发前需补全授权文件 |
| `sam3-detr-lora-main` | SAM License | 代码与权重同受 SAM License 约束 |
| `rembg-tfjs` | MIT | 复刻 rembg（MIT）；U2Net 权重来自 rembg 发布物，仅本地转换使用，`weights.bin` 不入库 |

## 体积与版本库维护

- 依赖目录：`sift-tfjs/` 的 `node_modules/` 约 272 MB、`patchcore-tfjs/` 约 302 MB、`minimind-o-tfjs/` 约 1.7 GB，均已被根 [.gitignore](../.gitignore) 的 `node_modules/` 规则忽略，不会入库。
- `nanosam-tfjs` 入库约 37.4 MB 的 `models/weights.bin`（转换产物，可用 `scripts/convert_weights.py` 重建）与约 70 MB 的 PyTorch 参考输出；调试用的 `models/reference/dbg*_*.f32` 已在本地 `.gitignore` 中排除。主工程 `TrainingWeb/models/nanosam/` 复用同一份 `manifest.json` + `weights.bin`，不重复入库。
- `patchcore-tfjs` 的 `models/`、`outputs/`、`data/` 与 `minimind-o-tfjs` 的 `models/`、`outputs/`、`*.bin`、`*.pth`、`browser/minimind-o.js` 均被各自 `.gitignore` 排除；`jepa-mnist-tfjs` 的 `models*/` 与 `train-*.log` 同样不入库。以上目录的磁盘占用仍计入上表。
- `patchcore-tfjs/deploy/`（约 22 MB）包含 patchcore.org 浏览器版的静态页面与 MobileNetV4 `.pcm` 权重，是当前少数入库的大体积参考产物；如只需算法，可只保留 `src/` 与 `scripts/`。
- `sift-tfjs`、`dedodev2_tfjs`、`yolo26-tfjs`、`progressive-dynamic-graph-image-segmentation-tfjs` 为纯源码（各约 0.1 MB），适合直接随仓库保存。
- `ModelViewer/` 是 `netron-main/source/` 的浏览器子集（约 30 MB），已随主工程入库并纳入 PyInstaller 打包；`reference/netron-main/` 保留完整快照用于重同步。
- `reference/` 下已有约 **21 276** 个文件被主仓库跟踪；新增大型源码快照会显著增大仓库体积，导入前建议先确认是否只保留关键子目录。
- `tools/patchcore-browser/dist/` 与 `tools/sam3-onnx-browser/dist/` 的 EXE（约 12 MB / 306 MB）被根 `.gitignore` 的 `dist/` 规则排除，需要本地重新构建；SAM3 权重依赖 `pretrain_models/sam3_onnx/onnx/`，该目录的 `*.onnx*` 也被忽略。
- `TrainingWeb/patchcore/` 约 11 MB，其中 `dataset/grid/` 约 8.5 MB 与 `tests/mvtec_ad1/grid/` 内容相同，是为浏览器直接访问而保留的副本；主工程打包会把整个目录带入产物。
- SAM3 的 Q4F16 权重约 289 MB 不随 Git 分发，但 `build_exe.py` 会在本地存在时通过 `--add-data` 打进单文件 EXE；缺少权重时仍可启动主程序，仅 SAM3 功能返回「模型不可用」。
- `nanodet-plus-tfjs_2612101031/nanodet-plus-tfjs` 与 `vit-mnist-tfjs_2612111155/vit-mnist-tfjs` 内含独立 `.git` 目录（前者约 84 MB），主仓库不会跟踪其历史；如需更新，按原仓库方式拉取后整体替换快照。
- `tests/mvtec_ad2/` 下的 AVIF 通过 Git LFS 跟踪（见根 [.gitattributes](../.gitattributes)），克隆后需执行 `git lfs pull`。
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
- `patchcore-tfjs/README.md` 未覆盖 `deploy/` 目录（patchcore.org 与 anomaly 站点的离线镜像），该部分仅作部署参考，与 TF.js 移植实现无关。
- `minimind-o-tfjs` 的 Node 侧真实训练依赖 `@tensorflow/tfjs-node`；未安装时回退纯 JS CPU，只适合冒烟与演示，`node_modules/` 约 1.7 GB 也不随仓库分发。
- `progressive-dynamic-graph-image-segmentation-tfjs` 未附许可证文件，且页面依赖仓库内 `tests/*.avif`，以 `file://` 打开需自行准备测试图，建议用 `python -m http.server`。
- `sam3_lora-main` 的 README 标注 Apache-2.0 但仓库内没有 LICENSE 文件，`sam3-detr-lora-main` 实际为 SAM License，引用或再分发前需按各自授权确认。
- `tools/` 下两个 EXE 均需本机 .NET Framework 4.8 与 .NET SDK 构建；PatchCoreBrowser 还依赖 WebView2 Runtime，Sam3SegmentationStudio 依赖 `pretrain_models/sam3_onnx/onnx/` 的四个 ONNX 文件。
- 标注页的 SAM3 走 Python `onnxruntime` CPU，首次图像编码约 1–3 分钟（本机实测 97–147 s），同一图片同一帧的后续提示只解码（约 0.25–0.45 s）；HTTP 请求为同步长任务，前端需保留进度提示，避免误判卡死。
- SAM3 导入标注时生成 `polygon` 区域，不再经过旋转矩形拟合；导出 JSON 的坐标始终对应原始分辨率，动画 AVIF 通过 `frame_index` 标识帧。
