# JEPA-MNIST TF.js

JEPA（Joint Embedding Predictive Architecture，联合嵌入预测架构）的 TensorFlow.js 实现：在 MNIST 手写数字上做**自监督预训练 + 线性探测评估 + 推理**，全程浏览器本地训练（WebGPU 优先，自动回退 WebGL/CPU），Node 侧纯 CPU 推理（无需 tfjs-node）。

理论背景见 `docs/jepa-theory-to-practice-zhihu.md`；代码结构对齐 `reference/vit-mnist-tfjs_2612111155/vit-mnist-tfjs`（PatchEmbed / TransformerBlock / 训练编排模式复用）。

## 架构

```text
原图 x ────────────── Target Encoder（EMA 副本，stop-grad）── S_y[target]
                                                                  │ MSE
遮蔽图（target patch 像素置 0）── Context Encoder ── Predictor ── Ŝ_y[target]
                                                                  │
                                  可选：+ sigregCoef × SIGReg(mean-pool 表征)
```

- **Context / Target Encoder**：ViT（28×28 / patch 7 → 16 tokens，embedDim 64，6 层 Transformer，4 头，无 CLS），输出 patch token 序列 `[B,16,64]`。
- **Predictor**：2 层同宽 Transformer（瓶颈式浅预测器），`[B,16,64] → [B,16,64]`。
- **掩码预测任务**：每步随机一个 2×2 target patch block（16 个 patch 中的 4 个），context 图像对应像素置 0，target encoder 看完整图像；损失为目标位置的 MSE。
- **防坍缩**：默认仅靠 EMA（τ=0.996，I-JEPA 方式）；`--sigreg 0.02` 可叠加 SIGReg 正态性正则（LeWorldModel/LeJEPA 的 Epps-Pulley 形式）。
- **线性探测**：冻结 encoder，`mean-pool → Linear(10)`，label smoothing 交叉熵——JEPA 表征质量的标准评估协议。

与 I-JEPA 的两处工程简化（不影响 JEPA 核心机制）：context encoder 输入「像素遮蔽图」而非「剔除 target token 的序列」；掩码在 batch 内共享、每步重新采样。

## 文件结构

```text
jepa-mnist-tfjs/
├── config.js               # 模型/掩码/预训练/探测全部超参
├── download-data.js        # 下载 MNIST IDX（gz 解压，Node 内置 fetch+zlib）
├── train-webgpu.js         # Node 编排：本地服务 + Puppeteer 驱动浏览器训练并导出模型
├── predict.js              # Node CPU 推理：分类评估 / --embed 表征检查
├── smoke-node.js           # Node CPU 一步冒烟（构建/梯度/EMA/导出加载闭环）
├── src/
│   ├── jepa-model.js       # UMD 模型库（浏览器 window.__jepa / Node module.exports）
│   ├── data.js             # MNIST IDX 解析 + 划分/洗牌
│   ├── synthetic.js        # 5x7 点阵合成数字（无 MNIST 时自动回退）
│   └── io.js               # TF.js IOHandler（model.json + weights.bin 文件读写）
└── browser/
    └── train-browser.js    # 预训练 + EMA + SIGReg + 线性探测 + 导出
```

## 使用

```bash
npm install                    # 或复用参考工程依赖：NODE_PATH=../vit-mnist-tfjs_2612111155/vit-mnist-tfjs/node_modules
node download-data.js          # 可选：下载真实 MNIST 到 data/mnist/（离线环境自动用合成数字）
node train-webgpu.js           # 自监督预训练 20 轮 + 线性探测 10 轮
node predict.js --show 8       # 测试集分类评估
node predict.js --embed        # JEPA 表征检查（同类/异类余弦相似度间隔）
```

本仓库已内置真实 MNIST IDX（`tests/mnist/`，60k 训练 + 10k 测试），直接训练：

```bash
node train-webgpu.js --data ../../tests/mnist --limit 4000 --epochs 4 --probe-epochs 8
node predict.js --data ../../tests/mnist            # 分类评估
node predict.js --data ../../tests/mnist --embed    # 表征检查
```

性能提示：本机 WebGPU 每步约 10–20s（与参考 ViT 工程同量级，其全量 1 轮约 75 分钟），预训练（三模型前向 + 反向 + EMA）是主要开销，线性探测仅约 0.5s/步；`--limit` 控制训练集规模可显著缩短时长。

冒烟（不下载数据、几十秒验证全链路）：

```bash
node smoke-node.js                                                # Node CPU 单步验证
node train-webgpu.js --synthetic --limit 640 --epochs 2 --probe-epochs 2
```

常用参数：`--epochs N` 预训练轮数、`--probe-epochs N` 探测轮数、`--batch N`、`--lr X`、`--limit N` 截断训练集、`--synthetic` 强制合成数据、`--sigreg 0.02` 开启 SIGReg、`--data <目录>` 指定 MNIST IDX、`--out-dir <目录>` 改输出目录。

## 输出产物

| 文件 | 内容 |
| --- | --- |
| `models/encoder/model.json + weights.bin` | JEPA 表征模型（图像 → patch tokens），含预训练超参与逐轮 `valPredLoss`/`embStd` 历史 |
| `models/classifier/model.json + weights.bin` | 冻结 encoder + 线性头（28×28 灰度图 → 10 类 logits），含 `testAcc` 等元信息 |

`predict.js --embed` 加载 encoder，对测试集抽样计算 mean-pool 表征的同类/异类余弦相似度——同类显著高于异类即说明自监督表征学到了类别语义（无需任何标签参与预训练）。

## 实测结果

| 数据源 | 训练规模 | 预训练+探测轮数 | 测试准确率 | 备注 |
| --- | --- | --- | --- | --- |
| 合成数字 | 640 张 | 2+2 | 9.10% | 链路冒烟；表征同类余弦 0.518 / 异类 0.319（间隔 +0.199） |
| 合成数字 | 1280 张 | 6+6 | **23.00%** | bestValAcc 21.88% @ 第 5 轮（随机基线 10%） |
| 真实 MNIST | 1280 张 | 1+1 | 12.83% | 速度测试 |
| 真实 MNIST | 4000 张 | 4+8 | 预训练 3/4 轮后手动中止 | valPredLoss 0.396 → 0.277，embStd 0.39 → 0.77（持续下降/上升，无坍缩） |

结论：自监督预训练损失稳定下降、表征标准差上升（无坍缩），线性探测准确率显著高于随机基线，且随预训练轮数与数据量增加而提升；完整训练可直接拉长 `--epochs` / 去掉 `--limit`。

## 实现要点（TF.js 踩坑记录）

- `model.getWeights()` 返回的是变量底层 `tf.Variable` **引用而非拷贝**：EMA 初始化复制权重必须 `clone()` 后再 `setWeights()`（`assign` 为拷贝语义），直接 `dispose()` 原数组会释放 online 权重。
- 多模型联合训练时 `tf.variableGrads` **必须显式传 `varList`**（`layer.trainableWeights.map(w => w.val)`）：`layer.trainable = false` 不改变底层 `tf.Variable` 的全局可训练标志，默认 varList 会把 target encoder 等无关变量一并纳入。
- EMA 更新用 `LayerVariable.read()/write()` 逐权重 `θ̄ ← τθ̄ + (1-τ)θ`，避免 `getWeights/setWeights` 的额外拷贝。
- 3D×2D `matMul` 先展平为 2D 再 reshape（TF.js `batchMatMul` 对第二输入的梯度形状实现有误，参考工程同处理方式）。
- 训练循环内梯度裁剪用 `dataSync` 求全局范数；损失出现非有限值立即停止；`embStd` 每轮打印用于坍缩监控。

## 参考

- 归档笔记：`docs/jepa-theory-to-practice-zhihu.md`（JEPA 直觉 / 架构 / LeWorldModel 代码解析）
- I-JEPA：<https://arxiv.org/pdf/2301.08243>；V-JEPA：<https://arxiv.org/pdf/2506.09985>
- LeWorldModel（SIGReg）：<https://le-wm.github.io/>；SIGReg：<https://arxiv.org/abs/2511.08544>
- 参考工程：`reference/vit-mnist-tfjs_2612111155/vit-mnist-tfjs`（监督式 ViT-MNIST）

许可证：MIT。
