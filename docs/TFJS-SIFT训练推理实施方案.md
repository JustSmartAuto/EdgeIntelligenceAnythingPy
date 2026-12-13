# TFJS-SIFT 训练推理实施方案

> 基于 `docs/SIFT参考代码.md`（CUDA 加速的 C# SIFT），在 `reference/sift-tfjs` 中用 **TensorFlow.js** 重新实现 SIFT 特征提取 / 匹配 / 相似度评估，并在经典 SIFT 之上构建可训练的 **Bag-of-Visual-Words** 图像分类管线，使其能在浏览器 GPU（WebGL / WebGPU）上运行，与项目现有 `TrainingWeb` 的 TFJS 基础设施复用。

---

## 1. 背景与目标

### 1.1 为什么做 TFJS 版 SIFT

项目已在 `TrainingWeb` / `reference/*-tfjs` 中落地了 NanoDet-Plus、ViT、NanoSAM、DeDoDe 等模型的浏览器端 TFJS 训练与推理（WebGPU 加速）。SIFT 是工业视觉里最常用的**经典（非深度学习）特征算法**，参考实现 `docs/SIFT参考代码.md` 是 CUDA/C# 版，依赖 NVIDIA GPU 与 CudaSift 原生库，无法在纯浏览器 / 无 CUDA 的工控机上运行。

把 SIFT 迁到 TFJS 的收益：

- **跨平台**：同一套代码在浏览器（WebGL/WebGPU）、Node、Electron 里运行，不依赖 CUDA 驱动。
- **复用基础设施**：与 `TrainingWeb/vendor/tfjs`、断点恢复、模型卡片等已有 TFJS 工程能力对齐。
- **可训练化**：SIFT 本身不可训练，但在其 128 维描述子之上可以构建 k-means 词袋 + 分类器，形成「模板学习 / 类别学习」的可训练管线，对应工业场景的「样本注册 → 判定」。

### 1.2 目标

1. 提供与 CUDA 参考实现**算法等价**的 SIFT 推理（特征点 + 128 维描述子 + 相似度评分），关键常量与公式严格对齐。
2. 提供两条「训练」路径：① 模板注册 + OK/NG 阈值学习；② BoVW 词袋训练 + 最近类原型分类。
3. 提供浏览器 Demo 与 Node Demo，开箱即用。
4. 给出落地到本项目的集成建议与分阶段验收清单。

---

## 2. 工程结构

实现位于 `reference/sift-tfjs`，布局对齐 `reference/nanodet-plus-tfjs`：

```
reference/sift-tfjs/
├── package.json          # name: sift-tfjs，依赖 @tensorflow/tfjs ^4.22.0
├── index.js              # Node 入口：按序加载 src/*.js 后 re-export 合并 API
├── index.html            # 浏览器 Demo（CDN 加载 tfjs，无需本地依赖）
├── README.md
├── .gitignore            # 忽略 node_modules / *.log
├── src/
│   ├── gaussian.js       # 高斯金字塔 + DoG 金字塔（张量化）
│   ├── sift.js           # SIFT 主流程：极值检测→细化→方向→128 维描述子
│   ├── matcher.js        # 距离矩阵 / Lowe 比率测试 / 相似度 / 模板缓存评估器
│   └── bovw.js           # k-means 词袋训练 + 图像编码 + 最近类原型分类
└── demo/
    └── node-demo.js      # Node 最小可运行示例
```

**模块加载约定**：所有 `src/*.js` 采用 UMD 模式，合并进共享命名空间 `globalThis.SiftTFJS`。加载顺序必须是 `gaussian → sift → matcher → bovw`（后加载的模块在已有命名空间上追加导出）。Node 下 `index.js` 按此顺序 `require`；浏览器下 `index.html` 按此顺序 `<script>` 引入。

---

## 3. 推理管线（Inference）

对应参考实现的 `sift_extract_features` + `sift_matcher`。逐环节如下：

### 3.1 图像 → 灰度张量

`src/sift.js` → `toGrayTensor(source, opts)`

- 输入支持 `tf.Tensor`（rank 2/3/4）或浏览器 `HTMLImageElement` / `HTMLCanvasElement`。
- 浏览器路径：按 `opts.maxDim` 等比缩放绘制到 canvas，`tf.browser.fromPixels(canvas, 1)` 取单通道，`/255` 归一化到 `[0,1]`，得到 `[1,H,W,1]`。
- Tensor 路径：rank 2 → `expandDims`；rank 4 多通道 → BT.601 灰度加权 `0.299R+0.587G+0.114B`。

### 3.2 高斯金字塔 + DoG 金字塔

`src/gaussian.js`

| 函数 | 对应参考 | 实现 |
| --- | --- | --- |
| `gaussianKernel2d(size, sigma)` | `image_ops.cu` 高斯核 | `tf.exp` + 归一化 |
| `blur(img, sigma)` | 高斯模糊 | `tf.conv2d`，核 `reshape([size,size,1,1])`，`padding='same'` |
| `downsample(img)` | 隔点下采样 | `tf.stridedSlice` stride `[1,2,2,1]` |
| `upsample(img)` | `SIFT_IMG_DBL=1` 首层上采样 | `tf.image.resizeBilinear` 2× |
| `buildGaussianPyramid` | 金字塔构建 | 每 octave `intvls+3` 层；首层 `SIFT_IMG_DBL` 上采样补模糊到 `sigma`；下一 octave 首层 = 本 octave 第 `intvls` 层下采样 |
| `buildDoGPyramid` | DoG | 相邻高斯层 `tf.sub` |

金字塔尺度递推：`sigTotal = sigma · 2^(i/intvls)`，层间 `diff = sqrt(sigTotal² − sigPrev²)`，与参考实现一致。

### 3.3 梯度（幅值 + 方向）

`src/sift.js` → `gradLevel(img)`

Sobel 算子（`conv2d`）求 `gx, gy`：
- `mag = sqrt(gx² + gy² + 1e-12)`
- `ori = atan2(gy, gx)` ∈ `[−π, π]`

对金字塔每个高斯层各算一次，缓存为 `{mag, ori, h, w}` 的 `Float32Array`，供方向赋值与描述子复用。

### 3.4 极值检测（张量化）

`src/sift.js` → `detectExtrema(stack, S, H, W, border)`

把每个 octave 的 DoG 层 `tf.stack` 成 `[1,S,H,W,1]`：

- 3×3×3 邻域最大值：`tf.maxPool3d(stack, [3,3,3], 1, 'same')`；最小值对 `-stack` 再 `maxPool3d` 取负。
- `extrema = (stack == maxMask) || (stack == minMask)`。
- 构造深度掩码（排除首尾 DoG 层，`s ∈ [1, S-2]`）与边界掩码（`border = SIFT_IMG_BORDER = 5`），`logicalAnd` 得到 `selected`。
- **坐标提取**：对 bool 张量做一次 `selected.dataSync()`，在 JS 中遍历 `[s,y,x]` 取真值坐标。
  > 说明：tfjs 的单参数 `tf.where` 不返回坐标（需异步 `whereAsync`）；小图的 bool 数组仅几十万字节，同步读取开销可忽略，且保持整体同步以兼容 `tf.tidy`。

### 3.5 关键点亚像素细化 + 对比度 / 边缘滤波

`src/sift.js` → `refineCandidate(stackArr, cand, …)`

- 对每个候选，取其 3×3×3 邻域（一次性 `stack.dataSync()` 后用平面索引读取，避免每候选 `slice+dataSync`）。
- 3D 梯度 `g` 与 Hessian `H`（中心差分），解 `offset = −H⁻¹g`（3×3 解析求逆 `det3`/`inv3`）。
- 迭代 `SIFT_MAX_INTERP_STEPS = 5` 次，直到 `|offset| < 0.5` 收敛；越界则丢弃。
- 对比度：`|D̂| = |D + 0.5·g·offset| < contrastThr` 则丢弃（`contrastThr = SIFT_CONTR_THR / intvls = 0.04/3`，与参考一致）。
- 边缘响应：x-y 平面 Hessian `tr²/det`，超过 `(curvThr+1)²/curvThr`（`curvThr=10`）则丢弃。

### 3.6 方向赋值

`src/sift.js` → `assignOrientations(kp, mag, ori, W, H)`

- 半径 `rad = round(SIFT_ORI_RADIUS · sclOctv)`（`ORI_RADIUS = 3.0·1.5 = 4.5`），高斯加权 `exp(−(dx²+dy²)/(2·σw²))`，`σw = SIFT_ORI_SIG_FCTR · sclOctv = 1.5·sclOctv`。
- 36 bin 方向直方图（`SIFT_ORI_HIST_BINS=36`），`SIFT_ORI_SMOOTH_PASSES=2` 次圆平滑。
- 取 `≥ SIFT_ORI_PEAK_RATIO · max = 0.8·max` 的峰，抛物线插值得到亚 bin 角度；一个关键点可产生多个方向。

### 3.7 128 维描述子

`src/sift.js` → `computeDescriptor(kp, mag, ori, W, H)`

- `histWidth = SIFT_DESCR_SCL_FCTR · sclOctv = 3.0·sclOctv`，窗口 `len = round(histWidth·√2·(d+1)/2)`，`d=SIFT_DESCR_WIDTH=4`。
- 像素按主方向旋转到 `(xRot, yRot)`，落入 4×4 网格；梯度方向 `obin = (ori − θ) mod 2π` 映射到 8 bin（`SIFT_DESCR_HIST_BINS=8`）。
- **三线性插值**（x/y/o 各 2 邻域）累加到 4×4×8 = 128 维；高斯窗加权 `w = m·exp(−(xRot²+yRot²)/(2·(d/2)²))`。
- 归一化 → 截断 `> SIFT_DESCR_MAG_THR=0.2` → 再归一化（`INT_DESCR_FCTR=512` 参考用于定点化，浮点版省略）。
- 关键点坐标 `Math.round` 后再索引 `mag/ori`（亚像素坐标必须取整，否则会产生非整数数组下标）。

### 3.8 结果打包

`src/sift.js` → `packResult(kps, imgShape, dbl)`

输出：
```js
{
  keypoints:   [{ x, y, octave, scale, orientation, response }, ...],
  descriptors: Float32Array(N * 128),
  numFeatures: N,
  imageSize:   [H, W]
}
```
坐标按 octave 与 `SIFT_IMG_DBL` 还原到原图坐标系。

### 3.9 特征匹配与相似度

`src/matcher.js`

| 函数 | 对应参考 | 实现 |
| --- | --- | --- |
| `distanceMatrix(a, b)` | `descriptor_distances_kernel` | `‖a−b‖² = ‖a‖² + ‖b‖² − 2a·bᵀ`，`tf.matMul` 展开 |
| `countMatches(a, b, ratioThr)` | Lowe 比率测试 | `tf.topk(−dist, 2)` 取最近/次近，`best/second < ratioThr=0.75` 计数 |
| `matchPairs(a, b, ratioThr)` | 匹配对列表 | 同上，输出 `[{aIdx, bIdx, dist}]` |
| `computeSimilarity(a, b, ratioThr)` | `sift_matcher_compute_similarity` | `score = 1 − exp(−3 · matches / minFeatures)`，截断 `[0,1]` |
| `compareImages(srcA, srcB, opts)` | `CudaSift.CompareImages` | 提取特征 + 匹配，返回相似度与匹配对 |
| `ImageSimilarityEvaluator` | `TemplateCache` / `ImageSimilarityEvaluator` | `Map<label, features>` 缓存模板，`preloadTemplate` / `evaluate` / `evaluateFromImages` |

> 相似度公式与常量严格对齐参考实现（`ratioThresh=0.75`，`score=1−exp(−3·r)`）。

---

## 4. 训练管线（Training）

SIFT 是经典算法，本身没有可学习参数。这里的「训练」指在 SIFT 描述子之上构建可学习的判别模型，提供两条路径。

### 4.1 路径一：模板注册 + OK/NG 阈值学习

**适用**：工业 OK/NG 判定、模板匹配、防错。无需大量标注。

流程：

1. **模板注册**：对每类（或 OK 标准图）提取 SIFT 特征，用 `ImageSimilarityEvaluator.preloadTemplate(label, features)` 缓存。
2. **标注集评分**：收集一批已知 OK / NG 样本，对每个样本计算与模板的相似度 `score = evaluate(sample, label)`。
3. **阈值学习**：在 `[0,1]` 上扫描阈值 `t`，找到使 OK 样本 `score ≥ t`、NG 样本 `score < t` 的最佳阈值（最大化 Youden 指数 `TPR−FPR`，或固定漏检率下最小化误检率）。
4. **推理**：新图提取特征 → `evaluate` 与模板相似度 → 与阈值比较输出 OK/NG。

阈值可持久化到配方 / `localStorage`，与项目现有「快速设置」参数表机制对齐。

### 4.2 路径二：Bag-of-Visual-Words（k-means 词袋 + 最近类原型）

**适用**：多类别图像分类、有标注训练集。`src/bovw.js` 已实现完整可运行版本。

训练：

1. `trainVocabulary(descList, K, opts)`：堆叠训练集所有 SIFT 描述子 → **k-means**（Lloyd 迭代：距离矩阵 `‖x‖²+‖c‖²−2xcᵀ` → `argMin` 分配 → `oneHot` 聚合求新中心 → 空簇保留旧中心），得到词表 `centers: [K,128]`。
2. `encodeImage(features, vocabulary)`：硬分配到最近单词 → K 维词频直方图 → L1 归一化。
3. `trainClassifier(samples, opts)`：按类别求平均直方图作为**类原型**，返回 `{ vocab, prototypes, labels }`。`serializeClassifier` / `deserializeClassifier` 支持 JSON 持久化。

推理：

4. `classify(features, classifier)`：新图编码为直方图 → 与各类原型做**余弦相似度** → 最近类即预测，返回 `{label, score, scores}`。

> k-means 与编码均为张量化实现，可运行在 WebGL/WebGPU；分类原型比对在 JS 中完成（类别数通常很小）。

---

## 5. 与 CUDA 参考实现的对应关系

| 参考实现（C / CUDA / C#） | TFJS 实现 | 精度对齐说明 |
| --- | --- | --- |
| `sift_extract_features` | `SiftTFJS.extractFeatures` | 常量全部对齐（见 §6） |
| `image_ops.cu` 高斯模糊/下采样 | `gaussian.js` | `conv2d` + `stridedSlice`，数值等价 |
| DoG 极值检测（逐像素循环） | `detectExtrema` | `maxPool3d` 3×3×3 向量化，结果等价 |
| 关键点 3D 二次拟合细化 | `refineCandidate` | 解析 3×3 求逆，公式一致 |
| 方向直方图（36 bin + 平滑 + 峰插值） | `assignOrientations` | 常量一致 |
| 128 维描述子（三线性插值 + 归一化） | `computeDescriptor` | 常量一致；浮点版省略 `INT_DESCR_FCTR` 定点缩放 |
| `descriptor_distances_kernel` | `distanceMatrix` | 欧氏距离，`matMul` 展开 |
| `sift_matcher_compute_similarity` | `computeSimilarity` | `1−exp(−3·matches/minF)`，逐位一致 |
| `CudaSift.CompareImages` | `compareImages` | 同语义 |
| `TemplateCache` / `ImageSimilarityEvaluator` | `ImageSimilarityEvaluator` | `Map` 缓存，API 对齐 |
| —（参考无训练） | `trainVocabulary` / `trainClassifier` / `classify` | 在 SIFT 之上新增的可训练分类 |

### 6. 算法常量（严格对齐 `SIFT参考代码.md`）

```
INTVLS=3, SIGMA=1.6, CONTR_THR=0.04, CURV_THR=10,
IMG_DBL=1, IMG_BORDER=5, MAX_INTERP_STEPS=5,
ORI_HIST_BINS=36, ORI_SIG_FCTR=1.5, ORI_RADIUS=4.5,
ORI_SMOOTH_PASSES=2, ORI_PEAK_RATIO=0.8,
DESCR_WIDTH=4, DESCR_HIST_BINS=8, DESCR_SCL_FCTR=3.0,
DESCR_MAG_THR=0.2, INT_DESCR_FCTR=512
ratioThresh = 0.75
similarity  = 1 − exp(−3 · matches / minFeatures)
```

---

## 7. 验证结果

在 Node（tfjs CPU 后端）用生成的棋盘格图像（160×160，`maxDim=160, maxKeypoints=400`）跑通全管线：

| 指标 | 结果 |
| --- | --- |
| 特征数 A / B（平移1px）/ C（不同图案） | 400 / 400 / 104 |
| 描述子非零元素占比 | 92.2% |
| 相似度 A-A（同图） | **0.6228**（130 对匹配） |
| 相似度 A-B（平移 1px） | **0.3576**（59 对匹配） |
| 相似度 A-C（不同） | **0.1090**（4 对匹配） |
| BoVW 直方图非零 bin（A/B/C, K=16） | 14 / 15 / 5 |
| BoVW 分类 | A→A、B→A、C→**C**，类间分数 1.000 vs 0.230 分离明显 |

数值核对：`1 − exp(−3 · 130/400) = 1 − exp(−0.975) = 0.6228`，与实现输出逐位吻合，证明相似度公式实现正确。匹配数随图像相似度单调下降，BoVW 分类正确，算法行为符合预期。

> 注：纯随机噪声图像会得到 0 匹配（描述子近似随机，无法通过 Lowe 比率测试），属正常现象；上述验证使用有边缘/角点的结构化图像。

---

## 8. 性能与局限

### 8.1 性能

- **张量化部分**（高斯金字塔、DoG、极值检测、距离矩阵、k-means）运行在 WebGL/WebGPU 后端，是性能主体；浏览器端应优先 `tf.setBackend('webgpu')`。
- **逐关键点部分**（细化、方向、描述子）在 JS 中循环，关键点极多时（>2000）偏慢。通过 `maxKeypoints` 截断、`maxDim` 缩小输入可控制。
- 实测 160×160 图在 Node CPU 后端提取约 3–5s/张（含金字塔构建）；WebGPU 后端预计显著加速张量化部分。

### 8.2 局限

- 当前为**算法参考实现**，未做 asm.js / WASM / 定点化优化，不追求与 CUDA 版的极致速度对齐。
- k-means 采用随机初始化（非 k-means++），多次训练结果略有差异；可固定种子复现。
- `computeSimilarity` 的匹配计数是**有向的**（以「当前图」为查询），与参考实现语义一致；如需对称分数可取两方向最小值或计数双向一致匹配。
- 纯平滑 / 低纹理图像关键点少且描述子区分度低，SIFT 本身的适用边界。

---

## 9. 落地到本项目的建议

1. **作为「经典算法 Space」接入**：在 `TrainingWeb` 新增一个 SIFT 推理面板（参考 `js/model-*.js` 的组织方式），用 `index.html` 的 Demo 逻辑封装，复用 `vendor/tfjs`。
2. **特征入库**：把提取的 `{keypoints, descriptors}` 作为样本元数据写入数据集服务（对齐 `training-dataset-import` 技能的 `training_*` 表思路），供模板匹配与 BoVW 训练复用，避免重复提取。
3. **阈值 / 词表持久化**：OK/NG 阈值与 BoVW 分类器（`serializeClassifier` 的 JSON）存到配方或模型卡片，与项目「模型卡片功能」（`docs/模型卡片功能实施方案.md`）打通。
4. **与深度学习模型互补**：SIFT 适合少样本 / 无 CUDA / 可解释场景，作为 NanoDet / ViT 之外的兜底或对比基线。
5. **WebGPU 优先**：在支持 WebGPU 的浏览器自动 `setBackend('webgpu')`（Demo 已实现），不支持时回退 WebGL / CPU。

---

## 10. 分阶段实施清单与验收

### 阶段一：推理对齐（已完成）

- [x] 高斯/DoG 金字塔、极值检测、细化、方向、128 维描述子实现
- [x] 匹配、相似度、模板缓存评估器实现
- [x] 与参考实现常量/公式对齐
- [x] Node Demo 跑通，数值核对通过（§7）
- 验收：同图相似度 > 平移图 > 不同图；相似度公式 `1−exp(−3r)` 数值吻合

### 阶段二：可训练管线（已完成）

- [x] BoVW k-means 词袋训练 + 图像编码 + 最近类原型分类
- [x] 分类器序列化/反序列化
- [x] Node Demo 验证分类正确
- 验收：多类样本训练后，训练集内分类准确率 = 100%；类间余弦分数有明显间隔

### 阶段三：浏览器集成（待落地）

- [ ] 把 `index.html` Demo 功能嵌入 `TrainingWeb` 面板
- [ ] WebGPU 后端优先 + 回退
- [ ] 关键点可视化（Demo 已含 canvas 绘制）
- 验收：浏览器上传图像 → 实时显示关键点 → 两图相似度 → 模板缓存评估

### 阶段四：工程化（待落地）

- [ ] 特征描述子入库 / 缓存，避免重复提取
- [ ] OK/NG 阈值学习界面与持久化
- [ ] BoVW 训练 UI（标注集选择 → 训练 → 分类报告）
- [ ] 与模型卡片 / 配方系统打通
- 验收：端到端「注册模板 → 采集样本 → 学习阈值 → 推理判定」流程可用

---

## 11. 相关文件

- 参考实现：[`docs/SIFT参考代码.md`](./SIFT参考代码.md)
- TFJS 实现：[`reference/sift-tfjs/`](../reference/sift-tfjs/)
  - [`src/gaussian.js`](../reference/sift-tfjs/src/gaussian.js)
  - [`src/sift.js`](../reference/sift-tfjs/src/sift.js)
  - [`src/matcher.js`](../reference/sift-tfjs/src/matcher.js)
  - [`src/bovw.js`](../reference/sift-tfjs/src/bovw.js)
  - 浏览器 Demo：[`index.html`](../reference/sift-tfjs/index.html)
  - Node Demo：[`demo/node-demo.js`](../reference/sift-tfjs/demo/node-demo.js)
- 同类参考工程：[`reference/nanodet-plus-tfjs/`](../reference/nanodet-plus-tfjs/)
- 项目 TFJS 前端：[`TrainingWeb/`](../TrainingWeb/)
