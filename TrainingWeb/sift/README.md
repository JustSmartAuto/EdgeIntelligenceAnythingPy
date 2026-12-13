# sift-tfjs

用 **TensorFlow.js**（WebGL / WebGPU）实现的 SIFT 特征提取、特征匹配、图像相似度评估与模板缓存，并在经典 SIFT 之上构建了可训练的 **Bag-of-Visual-Words（BoVW）** 图像分类管线。

参考实现来自 `docs/SIFT参考代码.md`（CUDA 加速的 C# SIFT），本目录是其 TFJS / 浏览器端对应物：把 CUDA kernel 换成张量化的 TFJS 算子，让 SIFT 能在浏览器 GPU 上运行，与项目现有的 `TrainingWeb/vendor/tfjs` 基础设施复用。

## 目录结构

```
sift-tfjs/
├── index.html              # 浏览器 Demo（提取/匹配/相似度/模板缓存/BoVW）
├── index.js                # Node 入口
├── package.json
├── src/
│   ├── gaussian.js         # 高斯金字塔 + DoG 金字塔（张量化）
│   ├── sift.js             # SIFT 主流程：极值检测→细化→方向→128维描述子
│   ├── matcher.js          # 距离矩阵 / Lowe 比率测试 / 相似度 / 模板缓存评估器
│   └── bovw.js             # k-means 词袋训练 + 图像编码 + 最近类原型分类
└── demo/
    └── node-demo.js        # Node 最小可运行示例
```

## 快速开始

### 浏览器

```bash
npx http-server . -p 5174
# 打开 http://localhost:5174
```

`index.html` 从 CDN 加载 `@tensorflow/tfjs`，无需本地依赖。选择三张图即可演示完整流程。

### Node

```bash
npm install
node demo/node-demo.js
```

## API

```js
const SiftTFJS = require('./index.js');  // Node；浏览器中为全局 window.SiftTFJS

// 1. 特征提取
const features = await SiftTFJS.extractFeatures(imageTensorOrImgElement, {
  maxDim: 320,        // 最长边缩放，加速
  maxKeypoints: 800,  // 按响应值截断
  contrastThr: 0.013, // 对比度阈值（默认 0.04/intvls）
  curvThr: 10         // 边缘响应阈值
});
// => { keypoints:[{x,y,scale,orientation,response}], descriptors:Float32Array(N*128), numFeatures, imageSize }

// 2. 匹配与相似度
const sim = SiftTFJS.computeSimilarity(featuresA, featuresB, 0.75); // [0,1]
const pairs = SiftTFJS.matchPairs(featuresA, featuresB, 0.75);      // [{aIdx,bIdx,dist}]

// 3. 模板缓存评估器（对应参考实现 ImageSimilarityEvaluator）
const ev = new SiftTFJS.ImageSimilarityEvaluator();
ev.preloadTemplate('OK', templateFeatures);
const score = ev.evaluate(currentFeatures, 'OK');   // [0,1]

// 4. BoVW 训练 + 分类（可训练管线）
const clf = await SiftTFJS.trainClassifier([
  { label: 'OK', features: f1 }, { label: 'OK', features: f2 },
  { label: 'NG', features: f3 }
], { vocabSize: 64, iters: 50 });
const pred = SiftTFJS.classify(currentFeatures, clf); // {label, score, scores}
```

## 与 CUDA 参考实现的对应关系

| 参考实现（C/CUDA/C#） | TFJS 实现 | 说明 |
| --- | --- | --- |
| `sift_extract_features` | `SiftTFJS.extractFeatures` | 算法常量一致 |
| `image_ops` 高斯模糊 | `gaussian.js` `blur` | `tf.conv2d` 卷积核 |
| DoG 极值检测（逐像素循环） | `detectExtrema` | `tf.maxPool3d` 3×3×3 向量化 |
| 关键点细化（3D 二次拟合） | `refineCandidate` | 逐关键点（27 元素切片） |
| `descriptor_distances_kernel` | `distanceMatrix` | `tf.matMul` 展开欧氏距离 |
| `sift_matcher_compute_similarity` | `computeSimilarity` | `1 - exp(-3·matches/minF)` |
| `TemplateCache` / `ImageSimilarityEvaluator` | `ImageSimilarityEvaluator` | `Map<label, features>` |
| —（参考无） | `trainVocabulary` / `trainClassifier` | 在 SIFT 之上增加的可训练分类 |

## 算法常量

对齐 `docs/SIFT参考代码.md` 中 `sift_algorithm.cu`：
`INTVLS=3, SIGMA=1.6, CONTR_THR=0.04, CURV_THR=10, IMG_DBL=1, IMG_BORDER=5, ORI_HIST_BINS=36, ORI_PEAK_RATIO=0.8, DESCR_WIDTH=4, DESCR_HIST_BINS=8, DESCR_SCL_FCTR=3.0, DESCR_MAG_THR=0.2`。

## 已知限制

- 描述子方向/细化为逐关键点 JS 循环，关键点极多时（>2000）偏慢；可通过 `maxKeypoints` 控制。
- 当前为算法参考实现，未做 asm.js / WASM 级优化；WebGPU 后端能显著加速金字塔与距离矩阵。
- BoVW 的 k-means 采用随机初始化（非 k-means++），多次训练结果略有差异。

## 本项目集成（TrainingWeb）

- `TrainingWeb/sift/` 是 `reference/sift-tfjs` 的完整副本：`src/`（高斯/DoG、SIFT、匹配、BoVW）、Node 入口、`demo/node-demo.js` 与浏览器 Demo。
- 浏览器入口 `TrainingWeb/sift/index.html` 改为引用 `../vendor/tfjs` 本地依赖（WebGPU 后端优先、自动回退），离线可用，不再加载 CDN。
- 定位训练页 `TrainingWeb/train.html?task=locate` 新增「SIFT 特征定位（经典算法）」卡片，可在页面弹层内或新窗口打开工作台。
- 工作台在 Demo 基础上增加「定位匹配框」与分类器导入/导出，便于模板定位与 BoVW 结果复用。
- `reference/sift-tfjs/` 保持原样，便于与集成版本对照。
