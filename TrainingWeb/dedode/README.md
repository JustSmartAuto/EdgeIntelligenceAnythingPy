# dedodev2-tfjs

用 **TensorFlow.js** 复现 **DeDoDe v2 关键点检测器**（论文 *DeDoDe v2: Analyzing and Improving the DeDoDe Keypoint Detector*, arXiv:2404.08928）的完整算法链路：检测网络、目标概率图生成、训练期 NMS、覆盖率正则、旋转/翻转增强、分组学习率训练循环、推理 top-k 提取，全部为可运行的张量实现。

参考来源：`docs/DeDoDe_v2完整原理及参考代码.md`（含 PyTorch 原理实现）。本目录是该实现对 TFJS 的移植，并适配 NHWC 布局与浏览器/Node 双端运行。

## 目录结构

```
dedodev2_tfjs/
├── index.html              # 浏览器 Demo（检测/热力图/训练冒烟）
├── index.js                # Node 入口
├── package.json
├── src/
│   ├── ops.js              # 高斯模糊、NMS、逐对 top-k、grid_sample、GroupNorm、旋转/翻转
│   ├── detector.js         # 检测器网络（U-Net 编解码 + GroupNorm）
│   ├── targets.js          # 目标概率图生成 + 位姿投影网格 / 单应网格
│   ├── losses.js           # 检测交叉熵 + 覆盖率正则（式 1）
│   ├── augment.js          # {0,90,180,270} 旋转 + 水平翻转（图像/掩码/关键点/网格同步）
│   ├── train.js            # 训练循环 + 编码器/解码器分组 Adam
│   └── inference.js        # 推理：sigmoid → 可选 NMS → top-k 关键点
└── demo/
    ├── node-demo.js        # 推理演示
    └── train-smoke.js      # 训练链路冒烟测试 + checkpoint 落盘/恢复
```

## 快速开始

```bash
npm install

# 推理演示
npm run demo:node

# 训练链路冒烟（合成视图对，验证 loss 能下降、checkpoint 可恢复）
npm run train:smoke

# 浏览器演示
npm run demo:browser   # 打开 http://localhost:5175
```

浏览器演示从 CDN 加载 `@tensorflow/tfjs`，优先使用 WebGPU/WebGL 后端。

## 算法与代码的对应关系

| 论文/参考实现 | TFJS 实现 | 说明 |
| --- | --- | --- |
| `Detector`（enc1-3 / up2 / dec2 / up1 / dec1 / head） | `detector.js` `Detector` | 显式 `tf.variable`，便于分组优化与 JSON 存取 |
| `gaussian_kernel` / `gaussian_blur` | `ops.gaussianBlur` | depthwise 可分离高斯卷积 |
| `nms2d`（3.1 节，h=3） | `ops.nms2d` | `tf.maxPool` + `greaterEqual` 掩码 |
| `topk_per_pair`（3.3 节，逐对 top-k） | `ops.topkPerPair` | 每张图独立取 k，输出 0/1 目标 |
| `make_target`（2.1 节） | `targets.makeTarget` | 散点→平滑→互 warp 相乘→自监督→NMS→top-k |
| `build_warp_grid` | `targets.buildWarpGrid` | 内参/位姿/深度稠密投影 |
| `coverage_loss` / `detector_loss` | `losses.coverageLoss` / `detectorLoss` | σ=12.5 px，λ_cov 可配 |
| `augment`（3.3 节） | `augment.augmentPair` | 两视图同一随机变换，几何一致 |
| `train_one_epoch` | `train.train` / `trainStep` | encoder 2e-5 / decoder 1e-4 |
| `detect`（6.1 节） | `inference.detect` | sigmoid → 可选 NMS → top-k |

## 关键超参数（与论文一致）

| 项目 | 取值 | 出处 |
| --- | --- | --- |
| top-k 的 k | 1024 | 3.4 节 |
| 训练期 NMS 窗口 h | 3 | 3.1 节 |
| 先验强度 w | 50 | 3.4 节 |
| 检测先验平滑 σ | 0.5 px | 3.4 节 |
| 覆盖率正则 σ | 12.5 px | 式 (1) |
| 训练分辨率 / 图像对 | 512×512 / 10k | 3.2 节 |
| 学习率 | encoder 2e-5，decoder 1e-4 | 3.4 节 |
| 增强 | {0,90,180,270}° + 水平翻转 | 3.3 节 |

`createOptimizers()` 的默认值即为上表取值；`trainStep/train` 的 `k`、`nmsH` 等也可逐次覆盖。

## API 速览

```js
const DL = require('./index.js');            // 浏览器中为 window.DeDoDeTFJS

const model = new DL.Detector({ base: 32 });

// 推理
const out = DL.detect(model, imgTensor /* [1,H,W,3] 或 canvas */, { k: 1024, nms: false });
// => { keypoints: [{x, y, score}], width, height }

// 目标图 + 损失（训练）
const tgt = DL.makeTarget({ logitA, logitB, ptsA, ptsB, corr, gridBA, gridAB,
                            k: 1024, h: 3, priorStrength: 50, priorSigma: 0.5 });
const loss = DL.detectorLoss({ logitA, logitB, tgtA: tgt.tgtA, tgtB: tgt.tgtB,
                               mvsA, mvsB, wCov: 1.0, covSigma: 12.5 });

// 训练
await DL.train(model, batchFn, { steps: 10000, logEvery: 50 });
```

## 实现说明与差异

- **布局**：参考实现为 PyTorch NCHW；本实现统一 NHWC，`topkPerPair` 输出 `[B,H,W,1]` 目标图。
- **网络规模**：遵循文档给出的原理级 U-Net（`base` 可调）；官方 DeDoDe 使用 DINOv2 ViT 编码器 + 卷积解码器，替换 `Detector` 即可，训练/目标/损失逻辑不变。
- **权重**：默认随机初始化，`Detector.toJSON()/fromJSON()` 用于存取；可直接对接官方 `.pth` 转出的权重（按 `params()` 的命名映射）。
- **增强与 warp**：两视图使用同一随机旋转/翻转，`transformGrid` 同步变换采样网格，保证几何一致（若像参考实现那样逐视图独立增强，需要每步用位姿重算 warp）。
- **推理期 NMS**：论文 3.4 节指出会产生负面效果（降幅比 v1 小），故 `detect` 默认关闭。
- **训练数据**：仓库不含 MegaDepth；`train-smoke.js` 用合成平移视图验证链路，真实训练请接入 512×512 图像对与位姿/深度。

## 已知局限

- 无预训练权重，检测结果不具备论文精度；本目录定位为算法参考实现。
- `gridSample`/`topkPerPair` 含 `dataSync`，会打断 GPU 流水；大规模训练建议改为纯张量路径。
- 转置卷积使用 `tf.conv2dTranspose`，与 PyTorch `ConvTranspose2d` 的权重布局相反（本实现已按 `[kh,kw,outC,inC]` 存），迁移权重时需转置。

## 本项目集成（TrainingWeb）

- `TrainingWeb/dedode/` 是 `reference/dedodev2_tfjs` 的完整副本：`src/`（检测网络、目标图、损失、增强、训练、推理）、Node 入口、`demo/node-demo.js`、`demo/train-smoke.js`。
- 浏览器入口 `TrainingWeb/dedode/index.html` 改为引用 `../vendor/tfjs` 本地依赖（WebGPU 优先、自动回退），离线可用，不再加载 CDN。
- 在 Demo 基础上增加模型 JSON 导入/导出与嵌入模式状态上报，方便保存训练冒烟后的权重。
- 定位训练页 `TrainingWeb/train.html?task=locate` 新增「DeDoDe v2 特征定位」卡片，与 SIFT 工作台共用弹层。
- `reference/dedodev2_tfjs/` 保持原样，便于与集成版本对照。
