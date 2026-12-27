# Heuristic Learning TFJS MNIST — 实验报告

- 提交：`97280ec8` · 账本记录：115 条（append-only `results/trials.jsonl`）
- Policy 形态：代码即策略（TFJS 张量运算 + 显式拓扑规则 + 确定性原型记忆），无神经网络与梯度下降。

## 一、结构性迭代（dev seeds 0..19）

| 版本 | dev 准确率 | seed 均值 | 回归测试 | 结构改动 |
| --- | ---: | ---: | --- | --- |
| `v1_raw_centroid` | 79.63% | 79.60% | pass | Baseline code-as-policy: 28x28 raw-intensity nearest class mean, no geometric detector. |
| `v2_aligned_centroid` | 75.47% | 75.45% | pass | Structural edit: TFJS intensity centroid + padded gather alignment; raw nearest class mean preserved. |
| `v3_deskew_grid` | 75.32% | 75.15% | pass | Structural edit: second-moment skew detector, bucketed bilinear TFJS deskew, 14x14 pooled grid + row/column projections. |
| `v4_hybrid_rules` | 81.68% | 81.75% | pass | Structural edit: remove deskew; 16 topological features + explicit loop/aspect/quadrant rule guards combined with grid/projection distances. |
| `v5_multi_prototype` | 92.68% | 92.80% | pass | Structural edit: K=30 deterministic clustered prototypes per digit from 10,000 dev samples; hybrid channels + rules retained. |

## 二、标量/配置搜索（仅 dev，mean - 0.5*std）

- 候选数：108；最佳候选：`v6_tuned` dev 准确率 93.53%，稳健分 92.31%
- 最佳配置：`{"wGrid":1.3,"wProj":0.45,"wTopo":0.2,"wRaw":0,"ruleGain":1,"prototypesPerClass":30,"deskewSign":1,"topoThreshold":0.28}`

## 三、冻结评估（holdout / audit）

| split | 准确率 | 样本数 | 备注 |
| --- | ---: | ---: | --- |
| holdout | 91.93% | 4584 | Frozen final policy v6_tuned evaluated once on holdout seeds (no tuning). |
| audit | 92.63% | 6366 | Frozen final policy v6_tuned evaluated once on audit seeds (no tuning). |

## 四、失败分析与下一轮假设

### v1_raw_centroid

- **失败分析**：Raw pixel templates are sensitive to writing position; stroke drift produces large L2 distance.
- **下一假设**：Add explicit center-of-mass detector and integer-shift alignment before template matching.

### v2_aligned_centroid

- **失败分析**：Centroid alignment removes translation but 784-d raw templates remain noisy and slant-sensitive.
- **下一假设**：Add second-moment deskew and 14x14 pooled grid + projection profile channels.

### v3_deskew_grid

- **失败分析**：Bilinear deskew interpolation blurs strokes and hurts accuracy once pooled features are used; template distance alone also confuses topologically distinct pairs (0/8, 6/9, 1/7).
- **下一假设**：Drop deskew (keep centroid alignment), add 16 discrete topology detectors with explicit loop/aspect/quadrant rule guards.

### v4_hybrid_rules

- **失败分析**：A single class mean under-represents multimodal handwriting styles within each digit class.
- **下一假设**：Replace class means with deterministic k-means++ / Lloyd clustered prototype memory (K=30) per digit.

### v5_multi_prototype

- **失败分析**：Channel weights and rule gain are still hand-picked; farthest-point medoids were rejected because extreme outliers degraded typical samples.
- **下一假设**：Freeze structure and run scalar-only config search on dev seeds with mean - 0.5*std selection.

## 五、复现命令

```bash
cd reference/heuristic-learning-tfjs
npm install --registry=https://registry.npmmirror.com
npm run run                                   # 完整 HL 迭代 + 搜索 + 冻结评估
node src/cli.js infer --split audit --index 12 # 单样本推理
node src/cli.js eval --version v6_tuned --split audit
npm test
```
