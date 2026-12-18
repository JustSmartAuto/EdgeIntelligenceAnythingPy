# PatchCore · TensorFlow.js 移植

把 [`../patchcore-inspection-main`](../patchcore-inspection-main)（Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, <https://arxiv.org/abs/2106.08265>）的**训练（建库）与推理**完整移植到 TensorFlow.js：Wide-ResNet50-2 主干提特征、3×3 局部聚合、近似贪心 coreset 采样、FAISS 语义的最近邻打分、异常热图与图像级/像素级 AUROC 评估。

- 参考工程模式：[`../nanosam-tfjs`](../nanosam-tfjs)（CommonJS/UMD，无打包器，Node 编排 + 浏览器 WebGPU/WebGL）
- 主干拓扑与 `torchvision.models.wide_resnet50_2` 逐层一致，BatchNorm 在转换时折叠进卷积
- 本工程 **不依赖** 原仓库即可运行；原仓库只在「导出参考权重 / 对齐验证」时被调用

## 已验证的对齐结果

同一份输入（tiny 主干，64×64，合成数据），TF.js 与 PyTorch 原工程逐阶段比对（`node test/parity.js`）：

| 阶段 | max\|Δ\| | 对应原工程 |
| --- | ---: | --- |
| 预处理（Resize 256 / CenterCrop / Normalize） | `2.4e-7` | `transforms.Compose` |
| 主干 layer2 特征 | `7.5e-8` | `NetworkFeatureAggregator` |
| 主干 layer3 特征 | `3.9e-8` | 同上 |
| patch 特征（含跨层双线性对齐 + 自适应池化） | `7.7e-7` | `PatchMaker` + `Preprocessing` + `Aggregator` |
| patch 异常分数（平方 L2） | `5.5e-7` | `NearestNeighbourScorer` + `FaissNN` |
| 图像异常分数 | `4.5e-7` | `PatchMaker.score` |
| 异常图（双线性放大 + 高斯 σ=4） | `3.4e-7` | `RescaleSegmentor` |

端到端冒烟（`node test/smoke.js`，纯 JS、无需 Python）：图像级 AUROC `1.000`、像素级 AUROC `0.969`，模型重载后分数差 `1.6e-7`。

## 目录

```
patchcore-tfjs/
├── config.js                  # 默认超参（对齐 sample_training.sh）
├── src/
│   ├── ops.js                 # 卷积/最大池化/自适应池化/双线性缩放/高斯平滑/最近邻
│   ├── weights.js             # manifest.json + weights.bin 加载（Node fs / 浏览器 fetch）
│   ├── backbone.js            # Wide-ResNet（torchvision 拓扑）layer2/layer3 前向
│   ├── patchmaker.js          # nn.Unfold 3x3 的 patchify 与还原
│   ├── sampler.js             # identity / random / greedy / approx_greedy coreset
│   ├── patchcore.js           # embed / fit / predict / 模型参数
│   ├── metrics.js             # 图像级与像素级 AUROC（平局平均秩）
│   ├── image.js               # PNG 编解码、torchvision 预处理、热图叠加
│   ├── dataset.js             # MVTec 目录扫描（Node）
│   └── common.js              # CLI 公共逻辑（参数、模型存取）
├── train.js                   # 建库：正常样本 -> coreset -> memory bank
├── predict.js                 # 单图推理：分数 + 热图 PNG
├── evaluate.js                # 测试集评估：图像/像素 AUROC + results.csv
├── serve-demo.js              # 浏览器 Demo 静态服务
├── browser/demo.html|demo.js  # 上传图片 / 随机样例 -> 分数 + 热图
├── scripts/
│   ├── convert_weights.py     # PyTorch -> weights.bin + manifest.json（BN 折叠）
│   ├── export_reference.py    # 生成合成数据集 + PyTorch 参考输出
│   └── dump_stages.py         # 逐阶段中间张量，配合 parity --stages 定位偏差
├── test/
│   ├── parity.js              # 与 PyTorch 逐阶段数值对齐
│   └── smoke.js               # 端到端冒烟（自生成数据，无需 Python）
└── models/ outputs/ data/     # 权重、结果、数据集（均已 gitignore）
```

## 快速开始

依赖：Node ≥ 18；Python 侧仅在「转换预训练权重 / 对齐验证」时需要（`torch` + `torchvision`）。

```bash
npm install
```

### 1. 主干权重

```bash
# 真实 ImageNet 权重（需要联网下载一次 263MB，转换后 ~130MB）
python scripts/convert_weights.py --backbone wideresnet50 --pretrained

# 或小主干随机权重：用于流程/数值自检，不需要联网
python scripts/convert_weights.py --backbone tiny --seed 0
```

`--verify` 会把 torchvision 的随机权重装载进等价实现并逐层比对（layer2/layer3 max|Δ| = 0），不需要下载。

### 2. 建库（训练）

```bash
# 真实数据（MVTec AD 目录结构见下）
node train.js --data /path/to/mvtec --class bottle \
  --backbone wideresnet50 --resize 256 --imagesize 224 \
  --pretrain-dim 1024 --target-dim 1024 \
  --sampler approx_greedy --coreset 0.1 --out outputs/models/bottle

# 小数据/自检
node train.js --data data/synthetic --class synthetic --backbone tiny \
  --imagesize 64 --resize 64 --pretrain-dim 128 --target-dim 64 \
  --coreset 0.2 --out outputs/models/synth_tiny
```

### 3. 推理与评估

```bash
node predict.js --model outputs/models/bottle --image test.png --out outputs/heatmaps/test.png
node evaluate.js --model outputs/models/bottle --data /path/to/mvtec --class bottle --save-images
```

`evaluate.js` 输出 `results.json` / `results.csv`：图像级 AUROC、最佳 F1 阈值、像素级 AUROC（PRO 与原仓库一样因授权未实现）。

### 4. 浏览器 Demo

```bash
node serve-demo.js --model outputs/models/synth_tiny --backbone models/tiny \
                   --data data/synthetic --class synthetic
# 打开 http://127.0.0.1:8899/
```

后端优先 WebGPU，其次 WebGL，最后 CPU。实测（WebGL 回退、tiny 主干、64px）：首次推理约 23 s（含着色器编译），分数与控制台一致。

## 参数与模块映射

| 原工程 | 本工程 |
| --- | --- |
| `patchcore.py::PatchCore`（`embed`/`fit`/`predict`） | `src/patchcore.js` |
| `patchcore.py::PatchMaker`（`nn.Unfold(3,stride=1,padding=1)`） | `src/patchmaker.js` |
| `common.py::NetworkFeatureAggregator` + `ForwardHook` | `src/backbone.js`（只算到最后一个抽取层） |
| `common.py::Preprocessing` + `MeanMapper` + `Aggregator` | `embed()` 中的 `adaptiveAvgPool1d` 两级池化 |
| `common.py::NearestNeighbourScorer` + `FaissNN` | `ops.nearestNeighbours`（分块暴力搜索，返回平方 L2） |
| `common.py::RescaleSegmentor` | `ops.bilinearResize` + `ops.gaussianFilter2d` |
| `sampler.py` 四个采样器 | `src/sampler.js` |
| `metrics.py` | `src/metrics.js` |
| `datasets/mvtec.py` + `utils.py` | `src/image.js`（预处理）+ `src/dataset.js`（目录） |
| `backbones.py`（`wideresnet50`） | `scripts/convert_weights.py` |

| 原工程参数 | 本工程 |
| --- | --- |
| `-b wideresnet50` | `--backbone wideresnet50`（或 `--backboneDir <已转换目录>`） |
| `-le layer2 -le layer3` | `--layers layer2,layer3` |
| `--pretrain_embed_dimension 1024` | `--pretrain-dim 1024` |
| `--target_embed_dimension 1024` | `--target-dim 1024` |
| `--anomaly_scorer_num_nn 1` | `--numnn 1` |
| `--patchsize 3` | `--patchsize 3` |
| `sampler -p 0.1 approx_greedy_coreset` | `--sampler approx_greedy --coreset 0.1` |
| `dataset --resize 256 --imagesize 224` | `--resize 256 --imagesize 224` |
| `--save_patchcore_model` | 默认保存到 `--out` |

数据目录（与 MVTec AD 一致）：

```
mvtec/<class>/train/good/*.png
mvtec/<class>/test/<defect>/*.png
mvtec/<class>/ground_truth/<defect>/<name>_mask.png
```

## 算法流程

建库（`train.js`）：

1. 每张正常图 `Resize(256) → CenterCrop(224) → ImageNet 归一化`
2. 主干取 `layer2`（stride 8）与 `layer3`（stride 16）特征图
3. 各自做 3×3 unfold（零填充 1）→ 每 patch 的 `C×3×3` 向量；layer3 的 patch 网格用双线性（align_corners=False）对齐到 layer2 网格
4. 每层 patch 向量经 `adaptive_avg_pool1d` 统一到 `pretrain_dim`（默认 1024），两层拼接后再次 `adaptive_avg_pool1d` 到 `target_dim`（默认 1024）
5. 全部训练 patch 特征做近似贪心 coreset（默认 10%，投影 128 维）→ memory bank

推理（`predict.js` / `evaluate.js`）：

1. 同样的 embed 得到测试 patch 特征
2. 每个 patch 到 memory bank 的最近邻（`num_nn=1`，**平方** L2，与 faiss `IndexFlatL2` 一致）取均值
3. 图像分数 = 所有 patch 分数的最大值
4. patch 分数 reshape 成 `h×w` → 双线性放大到输入尺寸 → 高斯平滑（σ=4）得到异常图

## 权重与模型格式

主干权重（`scripts/convert_weights.py` 生成）：

- `manifest.json`：`spec`（`stemWidth`、每阶段 `width/out`、`blocks`、`strides`）+ 张量清单（name/shape/offset/length）
- `weights.bin`：按 offset 顺序紧密排列的 float32，卷积核为 TF 的 `HWIO`，BatchNorm 已折叠成 `bias`

模型目录（`train.js` 输出）：

- `model.json`：主干 `spec` 与相对路径、PatchCore 参数、bank 尺寸
- `bank.bin`：memory bank 的 float32 原始数据

小主干（`tiny`）没有 `models/` 目录时，`train.js` 会把随机初始化的权重一并写入模型目录，保证之后 `predict.js` / `evaluate.js` 能复现同一份主干。

## 实测记录

| 项目 | 配置 | 结果 |
| --- | --- | --- |
| 数值对齐（parity） | tiny 主干，64×64，identity 采样 | 全部阶段 max\|Δ\| ≤ 7.7e-7 |
| 冒烟（smoke） | tiny + random 采样 p=0.5，8 训练图 | bank 512→256，图像 AUROC 1.000，像素 AUROC 0.969 |
| coreset | tiny，384 patch，p=0.2 | `approx_greedy` 192 ms / `greedy` 279 ms，均 384→76 |
| 评估 | synth_tiny 模型，8 测试图（5 缺陷） | 图像 AUROC 1.000，像素 AUROC 0.991 |
| 浏览器 | WebGL 回退，tiny，64px | 分数 0.22365，首次推理 23.5 s |

> 以上 AUROC 来自**合成数据 + 随机权重**，只能说明流程与数值正确，不代表 MVTec 精度。真实精度需要 ImageNet 权重与 MVTec AD 数据集：原论文报告 WR50 基线平均图像级 AUROC 99.2%。

## 性能与限制

- **Node 纯 CPU 很慢**：tfjs 的 JS CPU 后端只适合小图/小主干/冒烟。真实 224×224 + Wide-ResNet50-2 的建库与推理建议：浏览器 WebGPU、或安装 `@tensorflow/tfjs-node`、或先用 `--limit` 限制训练图数量评估可行性。
- **coreset 复杂度**：近似贪心每步都要算「全部 patch vs 已选点」的距离，`N` 很大时（MVTec 单类约 60 万 patch）即使 GPU 也要跑一段时间；`greedy` 需要 N×N 矩阵，本实现限制 `N ≤ 20000`。
- **预处理差异**：`Resize` 按 torchvision 的 `antialias=True` 三角核实现；若你的 torchvision 版本仍用旧的非抗锯齿缩放，边界像素会有细微差别。
- **掩码正样本判定**：原工程 `metrics.py` 对 mask 做 `astype(int)` 截断，导致只有恰好 1.0 的像素算正样本；本工程用 `>= 1.0` 复现同一语义。
- **PRO 未实现**：与原仓库一致（授权原因）。
- 未加载 ImageNet 权重时（`tiny`），颜色/纹理所见即所得，但**不具备工业检测能力**。

## 踩坑记录

实现过程中真正影响数值对齐的几个点（都已修复，改动前请留意）：

1. **最大池化的补边方向**：TF.js `maxPool(..., 'same')` 在偶数尺寸上只补右下角，PyTorch 是四边各补 1。必须 `pad(-Infinity)` 后走 `'valid'`，否则从 stem 之后全错（本次 max\|Δ\| 从 5.7e-1 降到 7.2e-7）。
2. **`tf.pad` 不支持 `'reflect'`**：第三个参数是常量，传字符串会得到 `NaN`。高斯平滑必须用 `tf.mirrorPad(..., 'reflect')` 才能对齐 `scipy.ndimage.gaussian_filter(mode='reflect')`。
3. **双线性权重矩阵布局**：`bilinearMatrix` 的数据是 `[out, in]`（每行一个输出位置的权重），必须 `tensor2d(data, [out, in])` 并 `matMul(x, W, false, true)`；否则行列错位，特征全乱。
4. **源坐标要双向 clamp**：`align_corners=False` 时 `src = (d+0.5)*in/out - 0.5`，`src<0` 与 `src>in-1` 都要 clamp，否则首末位置的权重和不为 1。
5. **FAISS 返回的是平方 L2**：`IndexFlatL2` 的距离未开方，PatchCore 直接用它做分数。本实现保持平方语义，若改成欧氏距离，热图与分数尺度都会变（AUROC 不变但与其他工具对不上）。
6. **自适应池化不是简单的等分**：`adaptive_avg_pool1d` 的分箱是 `floor(j*L/out)` 到 `ceil((j+1)*L/out)`，`out > L` 时区间会重叠；本实现用 `cumsum + gather` 精确复现。
7. **coreset 的随机投影**：torch 版每次运行都用新的随机 `Linear`（不可复现），本实现用固定种子 + 同分布均匀初始化，并把种子写进模型参数。
8. **`PatchCore._embed` 返回的是 list**：原工程 `_detach` 对张量做列表推导，实际得到按行拆分的数组，`np.asarray` 后才还原成 `[N,D]`；对齐时按这个形状处理。

## 与主工程的关系

当前**未接入**主工程：主工程 `TrainingWeb/` 的分类/检测/分割训练页均没有无监督异常检测模块。本工程作为后续「PatchCore 异常检测工作台」的算法与权重来源，接入方式与 `TrainingWeb/nanosam/`、`TrainingWeb/dedode/` 一致：复制 `src/` 与 Node 入口，浏览器侧复用同一套 UMD 模块与 `manifest.json` + `bank.bin`。
