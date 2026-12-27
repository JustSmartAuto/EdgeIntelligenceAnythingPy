# Heuristic Learning × TensorFlow.js：MNIST 代码即策略学习与推理

本目录用 **Heuristic Learning（HL，代码即策略）** 的方法在 TensorFlow.js 上完成 MNIST 手写数字的学习与推理，数据集来自项目根目录 `tests/mnist/` 的原始 IDX 文件。

**核心声明：不训练神经网络，不使用梯度下降。** 策略（policy）就是可读的 JS 代码；TFJS 只负责张量代数（矩阵距离、池化、投影、对齐），学习过程由「结构性代码迭代 + 仅 dev 的标量搜索 + 确定性原型记忆 + append-only 账本 + 回归测试」构成，对应 `docs/启发式学习Heuristic_Learning完整整理.md` 与 `reference/learning-beyond-gradients-HL_2612271532/` 中的 HL Benchmark 设计。

## 一、HL 系统组成映射

| HL Benchmark 组件 | 本工程实现 |
| --- | --- |
| 程序策略（Program Policy） | `src/policies.js`：距离函数 + 显式规则守卫（洞数、宽高比、象限墨量、端点） |
| 状态表示（State Representation） | `src/features.js`：TFJS 质心对齐、二阶矩去斜、14×14 池化网格、行列投影、16 维离散拓扑特征 |
| 实验记忆（Memory） | 仅从 dev 样本构建的确定性 k-means++ / Lloyd 聚类原型（每类 K=30），无梯度 |
| 反馈入口（Feedback Channel） | dev 准确率、seed 均值/标准差、回归测试、混淆矩阵 |
| 实验记录（Experiment Records） | `results/trials.jsonl`（append-only，强制 `failure_analysis` / `next_hypothesis`）、`results/summary.csv` |
| 回放/测试（Replay / Tests） | `results/regression_golden.json` 固定 seed 回放 + `tests/test_hl.js` |
| 三段 Seed Split | dev `0..19`（train[0,20000)）、holdout `1000..1029`（train[20000,30000)）、audit `2000..2019`（test[0,10000)） |
| 结构/标量分离 | v1..v5 结构改动由代码迭代完成；v6 仅做标量权重搜索，且持有 holdout/audit 硬性守门 |

## 二、目录结构

```
reference/heuristic-learning-tfjs/
├── package.json
├── README.md
├── src/
│   ├── idx.js        # IDX 解析 + 三段 seed split + 守门
│   ├── features.js   # TFJS 状态表示（对齐/去斜/池化/投影）+ 离散拓扑检测器
│   ├── policies.js   # 代码策略 v1..v6、原型记忆、规则守卫、打分
│   ├── evaluate.js   # 评估、回归测试、账本写入
│   ├── search.js     # 仅 dev 的标量/配置搜索（mean - 0.5*std）
│   ├── ledger.js     # append-only JSONL 账本与 CSV 汇总
│   └── cli.js        # run / search / eval / infer / report 命令
├── tests/test_hl.js  # 回归与不变量测试
└── results/
    ├── trials.jsonl              # 追加式试验账本
    ├── summary.csv               # 账本 CSV 视图
    ├── regression_golden.json    # 冻结回归轨迹
    ├── search_best_mnist.json    # dev 上选出的最佳标量配置
    └── report.md                 # 自动生成的实验报告
```

## 三、快速开始

```bash
cd reference/heuristic-learning-tfjs
npm install --registry=https://registry.npmmirror.com
npm run run                                     # 完整 HL 迭代 + 搜索 + holdout/audit 冻结评估
npm test                                        # 回归与不变量测试
node src/cli.js infer --split audit --index 12  # 单样本推理（含置信度与拓扑特征）
node src/cli.js infer --split test --index 0 --json
node src/cli.js eval --version v6_tuned --split audit
```

## 四、策略与推理机制

对每张 28×28 图像：

1. 用 TFJS 计算灰度质心与二阶矩，按整数位移做 padded gather 对齐（消除书写位置漂移）；
2. 提取 14×14 平均池化网格（196 维）、行/列投影轮廓（56 维）、16 维离散拓扑特征（洞数、连通域、Euler 数、端点/分叉、宽高比、象限墨量、穿越次数等）；
3. 与 dev 上确定性聚类得到的每类 K=30 原型做 TFJS `matMul` 平方欧氏距离，按通道权重加权；
4. 减去显式规则守卫的加分（如 `holes >= 2` 强指向 8，`aspect < 0.38` 指向 1，上重右偏指向 7）；
5. 取最小距离类别作为推理结果，softmax(-distance) 仅用于置信度展示。

原型记忆是**无梯度的确定性聚类**，不包含任何神经网络权重；所有决策逻辑都在 `src/policies.js` 中可直接阅读与 code review。

## 五、实验结果（详见 `results/report.md`）

| 版本 | dev 准确率 | 说明 |
| --- | ---: | --- |
| `v1_raw_centroid` | 79.63% | 原始 28×28 最近类均值基线，位置漂移敏感 |
| `v2_aligned_centroid` | 75.47% | + TFJS 质心对齐；消除平移但 784 维原始模板仍噪声大 |
| `v3_deskew_grid` | 75.32% | + 二阶矩去斜、14×14 池化网格与投影；双线性插值模糊笔画，被后续版本移除 |
| `v4_hybrid_rules` | 81.68% | 去斜移除 + 16 维拓扑特征（含 Zhang-Suen 骨架端点/分叉）与显式规则守卫；单均值原型表达力不足 |
| `v5_multi_prototype` | 92.68% | + 每类 K=30 确定性 k-means++/Lloyd 聚类原型（10,000 dev 样本），结构冻结 |
| `v6_tuned` | **93.53%** | 仅标量权重搜索（108 候选，dev 限定，mean - 0.5×std） |

冻结评估（不参与任何调参）：
- **holdout**（train[20000,30000) 的 30 个 seed / 4,584 样本）：**91.93%**
- **audit**（t10k 的 20 个 seed / 6,366 样本）：**92.63%**
- 全量 `t10k` 10,000 样本：`v6_tuned` **92.54%**（9,254 / 10,000）
- 回归测试：`npm test` 9/9 通过；115 条 append-only 试验记录存于 `results/trials.jsonl`。
