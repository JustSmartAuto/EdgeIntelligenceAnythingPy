# PatchCore 异常检测开源项目完整总结：Anomalib 与 PatchCore-Inspection

本文档对工业异常检测领域最具代表性的两个 PatchCore 开源项目进行源码级完整总结与横向对比：
1. **`anomalib-main`**（Intel OpenVINO 开源的工业级视觉异常检测全栈框架，版本 `2.9.2.dev0`）
2. **`patchcore-inspection-main`**（Amazon AWS 官方论文参考实现，版本 `0.1.0`）

---

## 一、项目总览对比

| 对比维度 | `anomalib-main` | `patchcore-inspection-main` |
| --- | --- | --- |
| **定位** | 企业级、模块化视觉异常检测全栈框架（训练、评测、基准、部署一体化） | CVPR 2022 论文 *Towards Total Recall in Industrial Anomaly Detection* 官方轻量复现库 |
| **维护方 / 协议** | Intel OpenVINO / Apache-2.0 | Amazon AWS / Apache-2.0 |
| **版本** | `2.9.2.dev0`（Python `>=3.11`，PyTorch `>=2.10`，Lightning `>=2.6`） | `0.1.0`（PyTorch `>=1.10`，Click，FAISS） |
| **代码体量** | 大型框架（支持 35 种图像模型 + 2 种视频模型 + 20+ 数据集 + 全栈应用） | 轻量精炼（核心源码约 1,100 行，专注 PatchCore 单算法与 MVTec AD） |
| **PatchCore 实现特点** | 继承 `MemoryBankMixin` + `AnomalibModule`；纯 PyTorch 矩阵距离 + 分块计算；原生支持 ONNX / OpenVINO 导出与 NNCF 量化 | 官方原版实现；基于 `FAISS` 精确/近似最近邻检索；原生支持异构多主干网络集成（Ensemble） |
| **Coreset 采样** | `KCenterGreedy`（纯 PyTorch 实现） | `GreedyCoresetSampler`（精确）+ `ApproximateGreedyCoresetSampler`（低显存近似）+ `IdentitySampler` / `RandomSampler` |
| **评估指标** | `AUROC`、`AUPR`、`F1Score`、`AUPRO`、`PRO`、`PIMO`、自适应阈值 | 图像级/像素级 `AUROC`、像素级最优 F1 阈值（因协议原因未实现 `PRO`） |
| **部署与导出** | 支持 **PyTorch / ONNX / OpenVINO IR**（含 FP16 / INT8 PTQ / ACQ 压缩） | 仅支持 `patchcore_params.pkl` + `.faiss` 索引文件序列化 |
| **适用场景** | 生产部署、多算法对比、自定义数据集（`Folder`）、高分辨率切片集成（Tiled Ensemble） | 论文复现、算法原理学习、快速验证多主干网络集成效果 |

---

## 二、`anomalib-main` 项目深度解析

### 2.1 技术栈与依赖
- **核心框架**：`torch>=2.10.0`、`torchvision>=0.25.0`、`lightning>=2.6`、`torchmetrics>=1.8.2`、`timm`、`freia>=0.2`、`einops`
- **CLI 与配置**：`jsonargparse[signatures]`、`omegaconf`、`rich`
- **可选生态**：
  - `[openvino]`：`openvino>=2024.0`、`nncf>=2.10.0`、`onnx>=1.16.0`、`onnxscript`
  - `[clip]` / `[vlm]` / `[video]` / `[loggers]`（W&B、MLflow、TensorBoard、Gradio 等）
  - 硬件加速支持：`cpu`、`cu126`、`cu130`、`rocm`、`xpu`

### 2.2 顶层目录与核心包结构

```text
anomalib-main/
├── src/anomalib/
│   ├── models/            # 35 个图像模型 + 2 个视频模型 + 共享组件 (components/)
│   │   ├── image/         # patchcore, mh_patchcore, padim, dinomaly, efficient_ad, fastflow, winclip, vlm_ad 等
│   │   ├── video/         # ai_vad, fuvas
│   │   └── components/    # TimmFeatureExtractor, KCenterGreedy, GaussianBlur2d, MemoryBankMixin 等
│   ├── data/              # 图像/视频/3D 深度数据模块 (MVTecAD, MVTecAD2, VisA, Folder, RealIAD 等)
│   ├── engine/            # 封装 Lightning Trainer 的高层 Engine 及加速器/策略/IO 插件
│   ├── cli/               # 基于 jsonargparse 的 AnomalibCLI 命令行入口
│   ├── metrics/           # AUROC, AUPR, F1Score, AUPRO, PRO, PIMO, Evaluator 与阈值器
│   ├── callbacks/         # ModelCheckpoint, Timer, TilerConfiguration, Visualizer, nncf 量化回调
│   ├── pre_processing/    # PreProcessor (基于 torchvision.transforms.v2)
│   ├── post_processing/   # PostProcessor (OneClass, MEBin 归一化与二值化)
│   ├── visualization/     # ImageVisualizer 异常热力图与掩码叠加渲染
│   ├── deploy/            # ExportType (ONNX/OPENVINO/TORCH) 与 TorchInferencer / OpenVINOInferencer
│   ├── pipelines/         # 多模型基准测试 (benchmark/) 与高分辨率切片集成 (tiled_ensemble/)
│   └── loggers/ & utils/  # 日志与通用工具
├── application/           # 全栈应用 (backend/, ui/, binary/, docker/)
├── tools/                 # 独立推理、切片集成及实验性工具
└── examples/              # API / CLI / Configs / Notebooks 示例
```

### 2.3 Anomalib 中 PatchCore 的源码实现

核心目录：`src/anomalib/models/image/patchcore/`
- **`lightning_model.py`**：`Patchcore(MemoryBankMixin, AnomalibModule)`
  - 设定 `learning_type = LearningType.ONE_CLASS`，`configure_optimizers()` 返回 `None`（无反向传播）。
  - 强制 `trainer_arguments`：`max_epochs=1`、`num_sanity_val_steps=0`、`gradient_clip_val=0`、`devices=1`。
- **`torch_model.py`**：`PatchcoreModel(DynamicBufferMixin, nn.Module)`
  1. **特征提取与局部聚合**：通过 `TimmFeatureExtractor`（默认 `wide_resnet50_2`，`layers=("layer2", "layer3")`）提取多尺度特征，使用 `AvgPool2d(3, 1, 1)` 进行局部邻域平滑，再双线性上采样对齐至首层空间分辨率并沿通道拼接。
  2. **记忆库构建与核心集下采样**：`training_step()` 收集所有正常样本的补丁嵌入至 `embedding_store`；`fit()` 结束时调用 `subsample_embedding(coreset_sampling_ratio=0.1)`，使用 `KCenterGreedy` 压缩为 `memory_bank`。
  3. **导出友好的最近邻与重加权评分**：
     - `nearest_neighbors()` 使用显式欧氏距离公式 `euclidean_dist()`（`||x||^2 + ||y||^2 - 2xy^T`）替代 `torch.cdist()`，避免 ONNX/OpenVINO 导出算子不兼容；常规推理按 `DEFAULT_CHUNK_SIZE = 1024` 分块计算，在 `torch.compiler.is_exporting()` 时自动关闭分块以支持动态 Batch。
     - `compute_anomaly_score()` 实现论文的密度感知重加权：找到最大距离补丁 $s^*$，检索其 `num_neighbors=9` 个近邻，计算 $1 - \text{softmax}(\text{distances})$ 作为权重乘以 $s^*$。
- **`anomaly_map.py`**：`AnomalyMapGenerator` 通过双线性插值上采样补丁异常得分，并经 `GaussianBlur2d(sigma=4)` 平滑生成像素级异常热力图。
- **相比原论文的工程增强**：支持任意 `timm` CNN 主干网络、可选 `Tiler` 大图切片、原生 FP16 推理，以及无缝导出至 ONNX / OpenVINO。

### 2.4 典型使用方式

**CLI 命令行**：
```bash
# 训练（拟合记忆库）
anomalib fit --model Patchcore --data MVTecAD --data.category bottle

# 验证 / 测试 / 预测
anomalib test --model Patchcore --data MVTecAD --ckpt_path <path>
anomalib predict --model Patchcore --data MVTecAD --ckpt_path <path>

# 导出至 OpenVINO / ONNX / Torch
anomalib export --model Patchcore --export_type openvino --ckpt_path <path>
```

**Python API**：
```python
from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.deploy import ExportType

datamodule = MVTecAD(category="bottle")
model = Patchcore(backbone="wide_resnet50_2", coreset_sampling_ratio=0.1)
engine = Engine()

engine.fit(model=model, datamodule=datamodule)
predictions = engine.predict(model=model, datamodule=datamodule)
engine.export(model=model, export_type=ExportType.OPENVINO)
```

---

## 三、`patchcore-inspection-main` 项目深度解析

### 3.1 依赖与项目结构

核心依赖：`torch>=1.10.0`、`torchvision>=0.11.1`、`faiss-cpu`（可选 `faiss-gpu`）、`timm`、`pretrainedmodels`、`click>=8.0.3`、`scikit-learn`、`scipy`、`scikit-image`。

```text
patchcore-inspection-main/
├── bin/
│   ├── run_patchcore.py               # 主入口：拟合、评估、保存单模型或集成模型
│   └── load_and_evaluate_patchcore.py # 独立入口：加载已保存的模型并评估
├── src/patchcore/
│   ├── patchcore.py                   # PatchCore (nn.Module) 与 PatchMaker (Unfold 切块)
│   ├── backbones.py                   # _BACKBONES 注册表（支持 40+ torchvision/timm/pretrainedmodels 主干）
│   ├── common.py                      # FaissNN, ApproximateFaissNN, NetworkFeatureAggregator, Preprocessing, Aggregator, RescaleSegmentor, NearestNeighbourScorer
│   ├── sampler.py                     # IdentitySampler, GreedyCoresetSampler, ApproximateGreedyCoresetSampler, RandomSampler
│   ├── metrics.py                     # 图像级/像素级 AUROC 与像素级最优 F1 阈值
│   ├── utils.py                       # 分割图绘制、结果 CSV 导出、随机种子与设备配置
│   └── datasets/mvtec.py              # DatasetSplit 与 MVTecDataset
├── sample_training.sh                 # WR50 基线与 3 主干集成复现脚本
├── sample_evaluation.sh               # 评估复现脚本
└── test/                              # 单元测试 (test_common.py, test_patchcore.py, test_sampler.py)
```

### 3.2 核心模块与算法流程

1. **特征提取与早停钩子（`common.py`）**：
   - `NetworkFeatureAggregator` 通过 `ForwardHook` 挂载到目标层（支持嵌套层如 `features.denseblock2`），并在到达最后一个目标层时抛出 `LastLayerToExtractReachedException` 提前终止前向传播，节省后续层计算开销。
2. **补丁化与多尺度聚合（`patchcore.py`、`common.py`）**：
   - `PatchMaker` 使用 `torch.nn.Unfold` 按指定 `patchsize` 与 `stride` 提取局部邻域补丁。
   - 深层小尺寸特征图经双线性插值对齐至参考分辨率；`Preprocessing`（`MeanMapper`）与 `Aggregator` 通过 `F.adaptive_avg_pool1d` 对齐各层通道维度并聚合到 `target_embed_dimension`。
3. **核心集下采样（`sampler.py`）**：
   - `GreedyCoresetSampler`：通过随机线性层将特征投影至 128 维，计算完整 $N \times N$ 欧氏距离矩阵后迭代贪心选取 `int(N * percentage)` 个点。
   - `ApproximateGreedyCoresetSampler`：显存友好版本，从 `number_of_starting_points=10` 个随机锚点初始化距离并迭代更新，无需构造完整 $N \times N$ 距离矩阵。
4. **最近邻检索与评分（`common.py`）**：
   - `FaissNN`（`IndexFlatL2` / `GpuIndexFlatL2`）与 `ApproximateFaissNN`（`IndexIVFPQ`，512 聚类中心、64 子量化器、8 bit）。
   - `NearestNeighbourScorer` 计算 k-NN 平均距离作为异常得分；`PatchMaker.score` 通过递归 `torch.max` 得到图像级异常分；`RescaleSegmentor` 双线性上采样并以 `scipy.ndimage.gaussian_filter(sigma=4)` 平滑。
5. **多主干网络集成（Ensemble）**：
   - 支持通过 CLI 链式子命令（如 `-b wideresnet101 resnext101 densenet201 -le 0.layer2 0.layer3 ...`）同时训练多个异构主干。
   - 推理时对各成员模型的图像级得分与像素级分割图分别进行 **Min-Max 归一化后求平均**。

### 3.3 典型 CLI 用法

`bin/run_patchcore.py` 采用 `click.group(chain=True)` 链式子命令设计：

```bash
python bin/run_patchcore.py \
  --gpu 0 --seed 0 --save_patchcore_model \
  --log_group MVTec_WR50 \
  patch_core -b wideresnet50 -le layer2 -le layer3 \
  sampler -p 0.1 approx_greedy_coreset \
  dataset --resize 256 --imagesize 224 -d bottle mvtec <MVTec数据集路径>
```

---

## 四、选型与实践建议

1. **优先选择 `anomalib-main` 的场景**：
   - 需要接入**自定义工业数据集**（直接使用 `Folder` DataModule 即可开箱即用）。
   - 需要**生产级部署**（导出 ONNX / OpenVINO IR、INT8/FP16 量化压缩、C++/Python 推理器集成）。
   - 需要**横向对比多种算法**（如 PatchCore vs PaDiM vs EfficientAD vs Dinomaly vs WinCLIP）或使用**高分辨率大图切片集成（Tiled Ensemble）**。
   - 需要完整的 **AUPRO / F1 / PIMO** 评估体系与可视化工具链。
2. **优先选择 `patchcore-inspection-main` 的场景**：
   - 需要在 **MVTec AD** 上严格复现论文官方基线（含 99.6% AUROC 的 3-主干网络集成）。
   - 需要学习 PatchCore 原始源码实现（代码精简、无框架黑盒，约 1,100 行即可通读全部细节）。
   - 需要直接基于 **FAISS** 构建或扩展大规模向量检索（如 `IndexIVFPQ` 近似搜索）。
