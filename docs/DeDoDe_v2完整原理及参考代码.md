# DeDoDe v2：分析并改进 DeDoDe 关键点检测器（完整原理及参考代码）

> **来源作者**：Johan Edstedt（Linköping University）、Georg Bökman（Chalmers University of Technology）、Zhenjun Zhao（CUHK / Texas A&M University）
> **原文链接**：https://arxiv.org/abs/2404.08928 （arXiv:2404.08928v1 [cs.CV]，2024-04-13）
> **中文解读**：https://zhuanlan.zhihu.com/p/693451388
> **官方代码与权重**：https://github.com/Parskatt/DeDoDe
> **归档整理**：2026-12-13（由本地保存的 arXiv HTML 经 markitdown 转换、人工翻译整理、公式还原为 XeLaTeX，并补充参考原理代码）

---

## 摘要

本文分析并改进了近期提出的 DeDoDe 关键点检测器，聚焦其几个关键问题：

1. **聚类问题**：DeDoDe 检出的关键点倾向于聚集在一起。通过在训练阶段对检测器的目标分布执行非极大值抑制（NMS）加以解决。
2. **数据增强问题**：DeDoDe 检测器对大角度旋转敏感。通过加入 90° 旋转与水平翻转增强解决。
3. **解耦评估问题**：DeDoDe 检测器与描述子解耦，导致下游可用性难以评估。改用预训练的稠密匹配器 RoMa 匹配关键点并评估两视图位姿估计。
4. **训练时间**：原始过长的训练反而损害性能，因此提出大幅缩短的训练 schedule。

将以上改进整合为 **DeDoDe v2**，配合原始 DeDoDe 描述子在 MegaDepth-1500 与 IMC2022 基准上评估。检测器显著提升位姿估计结果，IMC2022 挑战的 mAA 从 **75.9 提升到 78.3**。

---

## 1 引言

在多张同场景图像间获得对应像素，是计算机视觉的基石任务，也是绝大多数运动恢复结构（SfM）流程的核心环节。经典做法将两图对应求解拆为三个子任务：**关键点检测、描述、匹配**。本文聚焦关键点检测，在前沿的 DeDoDe 检测器基础上展开分析。

关键点是在强视角与光照变化下仍可被识别的局部图像特征。但“关键点究竟应该是什么”至今难以精确定义，社区对检测器训练过程的理解仍然不足。因此，彻底研究哪些组件真正重要，具有研究价值。本文正是这样一份分析，得到若干对 DeDoDe 训练流程的简单修改，显著提升其性能。

主要贡献：

1. 引入一系列训练增强，包括非极大值抑制与改进的数据增强（见第 3.1、3.3 节）。
2. 将 DeDoDe 检测器的训练时间缩短到单张 A100 GPU 上约 **20 分钟**，同时提升性能（见第 3.2 节）。
3. 详细记录了大量**经测试但无效**的修改，供读者参考（见第 3.4 节）。

---

## 2 相关工作

经典对应求解依赖关键点检测器与描述子，再用最近邻变体匹配描述子。有影响力的工作包括 Harris、Shi-Tomasi 角点检测器，以及基于尺度空间局部极值的 SIFT 检测器与描述子；这些经典方法多年来被 RootSIFT、HarrisZ、HarrisZ+ 等改进。

近年来，深度学习方法在检测与描述上日益流行，如 Tilde、SuperPoint、AffNet 及后续工作，相对手工方法取得显著提升。在检测器—描述子流水线之上，基于图神经网络的描述子匹配（如 SuperGlue 及后续工作）、端到端半稠密方法（始于 LoFTR）以及稠密图像匹配器（如 GLU-Net）开始被更多使用，但计算开销不可忽视。

DeDoDe 证明了更直接的检测器—描述子流水线仍可与较新的端到端方法竞争。Edstedt 等人建议将检测器与描述子训练**解耦**，降低检测器对同时训练的描述子的依赖，也使研究可只聚焦关键点检测器——这正是本文目标。

### 2.1 DeDoDe 检测器原理回顾

DeDoDe 的核心思想是：用运动恢复结构（SfM）重建得到的 3D 轨迹作为先验来训练检测器。思路是：把一个已有检测器（这里是 SIFT）输出的关键点经 SfM 流程过滤，得到“好”的关键点。为此，使用大型 MegaDepth 数据集（由互联网旅游景点图像做 SfM 重建得到）作为 SfM 轨迹、也即关键点先验的来源。

更具体地，DeDoDe 检测器的训练目标由两部分组成：

1. 预测的关键点概率图与目标概率图之间的**交叉熵**；
2. 鼓励概率在 MegaDepth MVS 区域上铺开的**覆盖率正则项**。

目标概率图的生成流程如下：

- 训练时采样重叠视图对；
- 每个视图概率图的基础目标，使用在两视图中均可见的 3D 轨迹的 2D 投影；
- 该基础目标经高斯卷积平滑；
- 将两视图的概率图互相 warp 到对方视图后相乘；
- 为加入自监督，再乘以各视图自身的预测概率图；
- 最后以自适应阈值二值化目标概率图，每批得到 $k$ 个关键点。

覆盖率正则项（论文式 (1)）：

$$
\mathcal{L}_{\text{coverage}} = \mathrm{CE}\Big(\mathcal{N}(0,\sigma^{2}) * p_{f_{\theta}},\;\; \mathcal{N}(0,\sigma^{2}) * p_{\text{MVS}}\Big), \qquad \sigma = 12.5 \text{ px}
$$

其中 $p_{f_{\theta}}$ 是检测器预测的概率图，$p_{\text{MVS}}$ 是 MegaDepth MVS 掩码，$\mathcal{N}(0,\sigma^{2})$ 为高斯平滑核，$*$ 表示卷积，$\mathrm{CE}$ 为交叉熵。

总的检测损失可写为：

$$
\mathcal{L}_{\text{det}} = \mathrm{CE}(p_{f_{\theta}},\; \hat{p}) + \lambda_{\text{cov}}\,\mathcal{L}_{\text{coverage}}
$$

其中 $\hat{p}$ 为按上述流程生成的二值化目标概率图。

---

## 3 分析与改进

### 3.1 防止聚类：训练期 NMS

观察发现原始 DeDoDe 检测器倾向于检出**聚类**（见图 1、图 2），这会降低关键点的多样性与覆盖度。但直接在测试时强制 NMS 效果并不好。

受 R2D2 的 peakiness loss 以及 ALIKED 内置 soft-NMS 启发，本文提出**训练期 NMS 目标**：在对后验检测分布执行 $h \times h$ NMS 之后再取 top-$k$。也就是说，将检测先验与检测器的 logit 预测合并后，额外要求得分必须是局部极大值才能被设为目标。实践中取 $h=3$ 效果最佳。这一简单改动缓解了原检测器的诸多问题。

形式化地，设合并后的得分为：

$$
s = \mathrm{sigmoid}(l_{f_{\theta}}) + w \cdot p_{\text{prior}}
$$

其中 $l_{f_{\theta}}$ 为检测器 logit，$p_{\text{prior}}$ 为经流程生成的目标先验，$w$ 为先验强度（DeDoDe 中取 50）。训练期 NMS 目标为：

$$
\hat{p} = \mathrm{TopK}\Big(\mathrm{NMS}_{h}(s),\; k\Big), \qquad h = 3,\; k = 1024
$$

> **注意**：这里的 NMS 作用在“目标分布”上，而不是像常规检测那样在推理后处理中抑制预测框——它把“必须是局部极大”这一约束直接写进训练目标，从而让网络学到稀疏、不聚类的输出。

### 3.2 训练时间

原始 DeDoDe 在 MegaDepth 上用 **800k** 图像对训练。作者发现：尽管训练过程中关键点的可重复性（甚至在测试集上）持续上升，但这并没有迁移到下游的两视图相对位姿估计目标上（图 3）。

由于检测器与描述子解耦，直接测量下游目标并不直观——测 AUC 似乎需要重新耦合目标，这是有问题的。本文改用 **RoMa** 匹配关键点来评估下游可用性。以此评估原始 DeDoDe 时发现：它很快对可重复性指标过拟合，而位姿估计性能在训练中下降。为确认检测器并非对场景过拟合，作者做了把测试场景也加入训练数据的实验——出人意料地，性能没有明显差异，下降曲线相似。这表明检测目标与位姿估计之间存在更根本的矛盾，留待未来研究。

无论原因如何，作者选择大幅缩短训练时间，设为 **10k** 图像对，性能显著提升，且训练仅需约 **20 分钟**（单张 A100）。

### 3.3 次要改进

**Top-$k$ 计算方式**：DeDoDe 在一个 minibatch 上计算 top-$k$（论文未明说，但在发布代码中可见），而非逐对计算。这放松了“每对必须包含若干匹配关键点”的假设，但难点在于困难的图像对可能只分到极少关键点。v2 改为**逐对独立计算** top-$k$。

**数据增强**：沿用 Steerers 的做法，用 $\{0, 90, 180, 270\}$ 度的随机旋转训练检测器，并额外加入随机水平翻转，使检测器对大角度旋转更鲁棒（图 4）。

### 3.4 无效改动（复现避坑）

本节记录若干经测试但对性能有负面或可忽略影响的假设，供复现者避坑。

- **推理时多样性参数 $\alpha$**：DeDoDe 推理时有一个事后局部密度估计，由参数 $\alpha$ 控制（DeDoDe 取 $\alpha=1/2$）。实验取 $\alpha \in [0.5, 1]$，未发现位姿估计结果显著提升。
- **检测先验平滑度 $\sigma$**：检测先验平滑假设为标准差 $\sigma=0.5$ 的正态分布。调大或调小均略差。
- **先验强度退火**：先验强度设为 50，实践中意味着先验检测总能进入 top-$k$ 目标。训练中衰减该强度会显著提升关键点可重复性，但同时显著降低下游位姿 AUC——推测是网络忽略了那些虽不那么可重复、但对位姿估计很重要的关键点。
- **top-$k$ 的 $k$**：取 $k \in [512, 2048]$，性能略有差异，但 DeDoDe 的 $k=1024$ 看似最优。
- **正则项**：改动覆盖率正则的 $\sigma$、移除正则、换成均匀正则，效果均可忽略或为负。
- **学习率**：默认解码器 $10^{-4}$、编码器 $2\times10^{-5}$，改动影响可忽略。
- **训练分辨率**：DeDoDe 在 $512\times512$ 训练、$784\times784$ 测试。尝试从 $784\times784$ 图像随机裁剪以缓解训练—测试分辨率差距，效果甚微。
- **推理期 NMS**：即便用训练期 NMS 训练，推理时事后施加 NMS 仍会使检测变差——但相比基线模型，性能下降幅度已显著降低。

---

## 4 实验

检测器在 MegaDepth 上训练 **10k** 图像对，沿用 DeDoDe 的训练划分。固定图像尺寸 $512\times512$，batch size 7，单张 A100 GPU 训练约 20 分钟。所有 SotA 实验在 $784\times784$ 分辨率下运行并采样 top-$k$ 关键点，描述子沿用 DeDoDe 的。

### 4.1 与 SotA 对比

**MegaDepth-1500 相对位姿**（AUC，越高越好；Unlimited 配置下 SiLK 与 DeDoDe 上限 30k 关键点）：

| 方法 ↓ \ AUC → | @5° | @10° | @20° |
| --- | --- | --- | --- |
| SuperPoint CVPRW'18 | 31.7 | 46.8 | 60.1 |
| DISK NeurIPS'20 | 36.7 | 52.9 | 65.9 |
| ALIKED TIM'23 | 41.9 | 58.4 | 71.7 |
| SiLK ICCV'23 | 39.9 | 55.1 | 66.9 |
| DeDoDe v1-L — v1-B 3DV'24 | 49.4 | 65.5 | 77.7 |
| **DeDoDe v2-L — v1-B** | **52.5** | **67.4** | **78.7** |
| DeDoDe C4-L — C4-B CVPR'24 | 51 | 67 | 79 |
| **DeDoDe v2-L — C4-B** | **52.6** | **67.9** | **79.5** |
| DeDoDe v1-L — v1-G 3DV'24 | 52.8 | 69.7 | 82.0 |
| **DeDoDe v2-L — v1-G** | **54.6** | **70.7** | **82.4** |
| DeDoDe v1-L — RoMa CVPR'24 | 55.1 | 71.6 | 83.5 |
| **DeDoDe v2-L — RoMa** | **57.6** | **73.3** | **84.4** |

**MegaDepth-1500-8k**（用 SotA RoMa 匹配器、仅 8k 关键点时）：

| 方法 | @5° | @10° | @20° |
| --- | --- | --- | --- |
| DeDoDe v1-L — RoMa | 52.9 | 69.9 | 82.2 |
| **DeDoDe v2-L — RoMa** | **54.9** | **71.4** | **83.1** |

**IMC2022**（隐藏测试集，mAA，越高越好；30k 关键点，MAGSAC++ 阈值 0.2 px，图像尺寸 $784\times784$）：

| 方法 | mAA @10 |
| --- | --- |
| DISK NeurIPS'20 | 64.8 |
| ALIKED IEEE-TIM'23 | 64.9 |
| SiLK ICCV'23 | 68.5 |
| DeDoDe v1-L — v1-B 3DV'24 | 72.9 |
| **DeDoDe v2-L — v1-B** | **74.7** |
| DeDoDe v1-L — v1-G 3DV'24 | 75.8 |
| **DeDoDe v2-L — v1-G** | **78.3** |

相对 DeDoDe 基线，IMC2022 上提升 **+2.5 mAA**。

### 4.2 定性示例

图 5 对比 DISK（多样但不具区分性）、DeDoDe（具区分性但聚类）、DeDoDe v2（兼具多样性与区分性）；图 6 为 DeDoDe v2 的匹配示例。

---

## 5 结论

本文提出了改进的关键点检测器 DeDoDe v2。通过分析原始检测器的问题并提出若干改进，在具挑战性的 IMC2022 与 MegaDepth-1500 相对位姿估计基准上达到新的 SotA。

**局限**：本文以经验方式分析并改进 DeDoDe 检测器，对部分底层问题仍缺乏理论理解。特别是，构造一个与相对位姿不矛盾的目标（见图 3）是未来值得研究的方向。

---

## 6 参考原理代码

以下给出一份忠实于论文方法的 PyTorch 参考实现，覆盖：检测器网络、目标概率图生成（SfM 轨迹 → 高斯平滑 → 双视图 warp 相乘 → 自监督 → 二值化）、**训练期 $3\times3$ NMS**、覆盖率正则损失、$\{0,90,180,270\}$ 旋转 + 水平翻转增强、**逐对** top-$k$，以及训练循环。代码用于理解原理与复现实验，生产使用请以官方仓库 `github.com/Parskatt/DeDoDe` 为准。

```python
# dedode_v2_reference.py  ——  DeDoDe v2 检测器原理参考实现
# 对应论文: DeDoDe v2: Analyzing and Improving the DeDoDe Keypoint Detector (arXiv 2404.08928)
# 仅作原理学习与复现参考, 生产用途请用官方代码: https://github.com/Parskatt/DeDoDe
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 超参数 (取自论文)
# ---------------------------------------------------------------------------
K = 1024              # top-k 关键点数量 (3.4 节: k=1024 最优)
NMS_H = 3             # 训练期 NMS 窗口 h=3 (3.1 节)
PRIOR_STRENGTH = 50   # 先验强度 (3.4 节: 取 50)
COV_SIGMA = 12.5      # 覆盖率正则高斯 sigma, 单位像素 (式 1)
PRIOR_SIGMA = 0.5     # 检测先验平滑 sigma (3.4 节)
TRAIN_SIZE = 512      # 训练分辨率 512x512 (第 4 节)
LR_DECODER = 1e-4     # 解码器学习率
LR_ENCODER = 2e-5     # 编码器学习率
ROTATIONS = (0, 90, 180, 270)   # 3.3 节增强


# ===========================================================================
# 1. 检测器网络: 输出与输入同分辨率的关键点 logit 图
#    (原理级简化: 编码-解码结构; 官方使用更大的 backbone)
# ===========================================================================
class Detector(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 32):
        super().__init__()
        self.enc1 = self._block(in_ch, base)
        self.enc2 = self._block(base, base * 2)
        self.enc3 = self._block(base * 2, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = self._block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = self._block(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    @staticmethod
    def _block(ci, co):
        return nn.Sequential(
            nn.Conv2d(ci, co, 3, 1, 1), nn.GroupNorm(8, co), nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, 1, 1), nn.GroupNorm(8, co), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)                      # B, base,   H,   W
        e2 = self.enc2(F.max_pool2d(e1, 2))    # B, base*2, H/2, W/2
        e3 = self.enc3(F.max_pool2d(e2, 2))    # B, base*4, H/4, W/4
        d2 = self.dec2(torch.cat([self.up2(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)                   # B, 1, H, W  (logit)


# ===========================================================================
# 2. 高斯平滑核 (对应 N(0, sigma^2) *)
# ===========================================================================
def gaussian_kernel(sigma: float, device, dtype) -> torch.Tensor:
    radius = max(1, int(math.ceil(3 * sigma)))
    xs = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g = torch.exp(-(xs ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k = g[:, None] * g[None, :]               # 可分离 2D 高斯
    return k[None, None]


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if x.dim() == 3:
        x = x.unsqueeze(1)
    k = gaussian_kernel(sigma, x.device, x.dtype)
    pad = k.shape[-1] // 2
    return F.conv2d(x, k.expand(x.shape[1], -1, -1, -1), padding=pad, groups=x.shape[1])


# ===========================================================================
# 3. 训练期 NMS: 要求得分是 h x h 局部极大
#    论文 3.1 节: 在合并后验上做 h x h NMS 后再 top-k
# ===========================================================================
def nms2d(score: torch.Tensor, h: int = NMS_H) -> torch.Tensor:
    """逐元素保留 h x h 邻域内的局部极大, 其余置 0。score: B,1,H,W"""
    pad = h // 2
    pooled = F.max_pool2d(score, kernel_size=h, stride=1, padding=pad)
    return score * (score >= pooled - 1e-12).to(score.dtype)


def topk_per_pair(score: torch.Tensor, k: int) -> torch.Tensor:
    """逐对 (逐张图) 取前 k 个, 返回 0/1 目标图。score: B,1,H,W"""
    B, _, H, W = score.shape
    flat = score.reshape(B, -1)
    kk = min(k, flat.shape[1])
    vals, idx = torch.topk(flat, kk, dim=1)
    target = torch.zeros_like(flat)
    target.scatter_(1, idx, 1.0)
    return target.reshape(B, 1, H, W)


# ===========================================================================
# 4. 目标概率图生成 (论文 2.1 节流程)
#    输入: 两视图预测 logit lA,lB; 3D 轨迹在两视图的投影坐标 ptsA,ptsB;
#          互相对应关系 (corr); MVS 掩码 mvsA,mvsB; 已知的相对单应 H 用于 warp。
#    这里用单应近似 warp (原理示意; 官方用深度+位姿稠密 warp)。
# ===========================================================================
def make_target(lA, lB, ptsA, ptsB, corr, mvsA, mvsB, H_BA, H_AB,
                k=K, h=NMS_H, prior_strength=PRIOR_STRENGTH,
                prior_sigma=PRIOR_SIGMA):
    device, dtype = lA.device, lA.dtype
    B, _, H, W = lA.shape

    def scatter_keypoints(pts):
        """把关键点坐标散到 HxW 图上, 再高斯平滑 -> 基础先验。"""
        base = torch.zeros(B, 1, H, W, device=device, dtype=dtype)
        for b in range(B):
            xy = pts[b].round().long()                 # N,2 -> (x,y)
            valid = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
            xy = xy[valid]
            base[b, 0, xy[:, 1], xy[:, 0]] = 1.0
        return gaussian_blur(base, prior_sigma)

    # (1) 基础目标: 两视图均可见的 3D 轨迹投影
    baseA = scatter_keypoints([ptsA[b][corr[b][:, 0]] for b in range(B)])
    baseB = scatter_keypoints([ptsB[b][corr[b][:, 1]] for b in range(B)])

    # (2) 高斯平滑后, 互相 warp 到对方视图并相乘
    def warp(x, H):
        return F.grid_sample(x, H, align_corners=False, mode='bilinear',
                             padding_mode='zeros')

    # grid_sample 需要归一化坐标网格: 这里 H_BA 为 BxHxWx2 预计算网格
    priorA = baseA * warp(baseB, H_BA)
    priorB = baseB * warp(baseA, H_AB)

    # (3) 自监督: 乘以预测概率图
    pA = torch.sigmoid(lA)
    pB = torch.sigmoid(lB)
    postA = priorA * pA
    postB = priorB * pB

    # (4) 训练期 NMS (局部极大) + 合并先验强度, 再逐对 top-k -> 二值目标
    scoreA = pA + prior_strength * postA
    scoreB = pB + prior_strength * postB
    tgtA = topk_per_pair(nms2d(scoreA, h), k)
    tgtB = topk_per_pair(nms2d(scoreB, h), k)
    return tgtA, tgtB


# ===========================================================================
# 5. 损失: 检测交叉熵 + 覆盖率正则 (式 1)
# ===========================================================================
def coverage_loss(p_pred, mvs, sigma=COV_SIGMA):
    smooth_pred = gaussian_blur(p_pred, sigma)
    smooth_mvs = gaussian_blur(mvs, sigma)
    smooth_pred = smooth_pred.clamp(1e-6, 1 - 1e-6)
    # CE(smooth_pred, smooth_mvs), 逐像素
    return F.binary_cross_entropy(smooth_pred, smooth_mvs.clamp(0, 1))


def detector_loss(lA, lB, tgtA, tgtB, pA, pB, mvsA, mvsB, w_cov=1.0):
    ce = (F.binary_cross_entropy_with_logits(lA, tgtA) +
          F.binary_cross_entropy_with_logits(lB, tgtB)) * 0.5
    cov = (coverage_loss(pA, mvsA) + coverage_loss(pB, mvsB)) * 0.5
    return ce + w_cov * cov, ce, cov


# ===========================================================================
# 6. 数据增强: 随机 {0,90,180,270} 旋转 + 随机水平翻转 (3.3 节)
#    关键点坐标同步变换。
# ===========================================================================
def augment(img, pts, mvs):
    B, _, H, W = img.shape
    angle = int(torch.randint(0, 4, (1,)).item()) * 90
    img = torch.rot90(img, angle // 90, dims=(2, 3))
    mvs = torch.rot90(mvs, angle // 90, dims=(2, 3))
    for b in range(B):
        x, y = pts[b][:, 0], pts[b][:, 1]
        if angle == 90:
            pts[b] = torch.stack([H - 1 - y, x], 1)
        elif angle == 180:
            pts[b] = torch.stack([W - 1 - x, H - 1 - y], 1)
        elif angle == 270:
            pts[b] = torch.stack([y, W - 1 - x], 1)
    if torch.rand(1).item() < 0.5:                      # 水平翻转
        img = torch.flip(img, dims=(3,))
        mvs = torch.flip(mvs, dims=(3,))
        for b in range(B):
            pts[b][:, 0] = W - 1 - pts[b][:, 0]
    return img, pts, mvs


# ===========================================================================
# 7. 训练循环 (10k 图像对, 单 A100 约 20 分钟; 3.2 节)
# ===========================================================================
def build_warp_grid(B, H, W, K_src, K_dst, R, t, depth_src, device):
    """构造源视图到目标视图的归一化采样网格 (原理级稠密 warp)。"""
    ys, xs = torch.meshgrid(torch.arange(H, device=device),
                            torch.arange(W, device=device), indexing='ij')
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).float()  # H,W,3
    # 反投影到源相机系: 这里简化, 深度取 depth_src
    rays = (torch.inverse(K_src)[None] @ pix[..., None])[..., 0]  # H,W,3
    pts3d = rays * depth_src[..., None]
    pts3d_h = torch.cat([pts3d, torch.ones_like(pts3d[..., :1])], -1)
    cam_dst = torch.cat([torch.cat([R, t], -1), torch.tensor([[0, 0, 0, 1.0]])], 0)
    proj = (cam_dst @ pts3d_h.reshape(-1, 4).T).T.reshape(H, W, 4)
    uv = proj[..., :2] / proj[..., 2:3].clamp_min(1e-6)
    # 归一化到 [-1,1]
    grid = torch.stack([2 * uv[..., 0] / (W - 1) - 1,
                        2 * uv[..., 1] / (H - 1) - 1], -1)
    return grid[None].expand(B, -1, -1, -1)


def train_one_epoch(model, loader, optim, device, iters_total=10_000):
    model.train()
    for i, batch in enumerate(loader):
        imgA, imgB, ptsA, ptsB, corr, mvsA, mvsB, Ks, depth, pose = batch
        imgA, imgB = imgA.to(device), imgB.to(device)
        mvsA, mvsB = mvsA.to(device), mvsB.to(device)
        imgA, ptsA, mvsA = augment(imgA, ptsA, mvsA)
        imgB, ptsB, mvsB = augment(imgB, ptsB, mvsB)

        lA, lB = model(imgA), model(imgB)
        pA, pB = torch.sigmoid(lA), torch.sigmoid(lB)

        B, _, H, W = lA.shape
        H_BA = build_warp_grid(B, H, W, Ks[1], Ks[0], pose['R'], pose['t'],
                               depth[1], device)
        H_AB = build_warp_grid(B, H, W, Ks[0], Ks[1], pose['R'].transpose(-1,-2),
                               -pose['R'].transpose(-1,-2) @ pose['t'], depth[0], device)

        tgtA, tgtB = make_target(lA, lB, ptsA, ptsB, corr, mvsA, mvsB, H_BA, H_AB)
        loss, ce, cov = detector_loss(lA, lB, tgtA, tgtB, pA, pB, mvsA, mvsB)

        optim.zero_grad()
        loss.backward()
        optim.step()
        if i % 50 == 0:
            print(f"iter {i}/{iters_total}  loss={loss.item():.4f}  "
                  f"ce={ce.item():.4f}  cov={cov.item():.4f}")
        if i >= iters_total:
            break


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Detector().to(dev)
    # 编码器 / 解码器分组学习率 (论文 3.4 节)
    enc_params, dec_params = [], []
    for n, p in net.named_parameters():
        (enc_params if any(n.startswith(s) for s in ("enc1", "enc2", "enc3"))
         else dec_params).append(p)
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": LR_ENCODER},
        {"params": dec_params, "lr": LR_DECODER},
    ])
    # train_one_epoch(net, your_megadepth_loader, opt, dev)
    print("DeDoDe v2 reference detector ready. Plug in a MegaDepth pair loader.")
```

### 6.1 推理：从概率图取关键点

```python
@torch.no_grad()
def detect(model, img, k=K, nms_h=NMS_H):
    """输入 Bx3xHxW, 返回关键点坐标与置信度。"""
    logit = model(img)
    prob = torch.sigmoid(logit)
    score = nms2d(prob, nms_h)                 # 推理期可选 NMS (3.4 节: 会略降性能但降幅变小)
    B, _, H, W = score.shape
    flat = score.reshape(B, -1)
    vals, idx = torch.topk(flat, k, dim=1)
    ys, xs = idx // W, idx % W
    return torch.stack([xs, ys], -1).float(), vals   # B,k,2 ; B,k
```

### 6.2 复现要点速查

| 项目 | DeDoDe v1 | DeDoDe v2 | 出处 |
| --- | --- | --- | --- |
| 训练图像对 | 800k | **10k** | 3.2 |
| 训练时长 | 数小时 | ~20 min / A100 | 3.2 |
| 训练期 NMS | 无 | **$3\times3$ 局部极大** | 3.1 |
| top-$k$ 范围 | minibatch | **逐对** | 3.3 |
| 旋转增强 | 无 | **$\{0,90,180,270\}$** | 3.3 |
| 水平翻转 | 无 | **加入** | 3.3 |
| top-$k$ 的 $k$ | 1024 | 1024 | 3.4 |
| 先验强度 | 50 | 50（不退火） | 3.4 |
| 先验平滑 $\sigma$ | 0.5 | 0.5 | 3.4 |
| 覆盖率 $\sigma$ | 12.5 | 12.5 | 式(1) |
| 评估匹配器 | — | **RoMa** 解耦评估 | 3.2 |

---

## 7 参考文献（论文原文）

1. Relja Arandjelović and Andrew Zisserman. Three things everyone should know to improve object retrieval. CVPR, 2012.
2. Daniel Barath 等. MAGSAC++, a fast, reliable and accurate robust estimator. CVPR, 2020.
3. Axel Barroso-Laguna 等. Key.Net: Keypoint detection by handcrafted and learned CNN filters. ICCV, 2019.
4. Fabio Bellavia and Dmytro Mishkin. HarrisZ+: Harris corner selection for next-gen image matching pipelines. Pattern Recognition Letters, 2022.
5. Fabio Bellavia, D Tegolo, and Cf Valenti. Improving Harris corner selection strategy. IET Computer Vision, 2011.
6. Georg Bökman and Fredrik Kahl. A case for using rotation invariant features in state of the art feature matchers. CVPR, 2022.
7. Georg Bökman, Johan Edstedt, Michael Felsberg, and Fredrik Kahl. Steerers: A framework for rotation equivariant keypoint descriptors. CVPR, 2024.
8. Hongkai Chen 等. ASpanFormer: Detector-free image matching with adaptive span transformer. ECCV, 2022.
9. Daniel DeTone, Tomasz Malisiewicz, and Andrew Rabinovich. SuperPoint: Self-supervised interest point detection and description. CVPR Workshops, 2018.
10. Mihai Dusmanu 等. D2-Net: A Trainable CNN for Joint Detection and Description of Local Features. CVPR, 2019.
11. Johan Edstedt 等. DKM: Dense kernelized feature matching for geometry estimation. CVPR, 2023.
12. **Johan Edstedt, Georg Bökman, Mårten Wadenbäck, and Michael Felsberg. DeDoDe: Detect, Don't Describe – Describe, Don't Detect for Local Feature Matching. 3DV, 2024.**
13. Johan Edstedt, Qiyu Sun, Georg Bökman, 等. RoMa: Robust dense feature matching. CVPR, 2024.
14. Pierre Gleize, Weiyao Wang, and Matt Feiszli. SiLK: Simple Learned Keypoints. ICCV, 2023.
15. Chris Harris, Mike Stephens, et al. A combined corner and edge detector. Alvey Vision Conference, 1988.
16. Addison Howard 等. Image matching challenge 2022, 2022.
17. Zhengqi Li and Noah Snavely. MegaDepth: Learning single-view depth prediction from internet photos. CVPR, 2018.
18. Philipp Lindenberger, Paul-Edouard Sarlin, and Marc Pollefeys. LightGlue: Local Feature Matching at Light Speed. ICCV, 2023.
19. David G Lowe. Distinctive image features from scale-invariant keypoints. IJCV, 2004.
20. Dmytro Mishkin, Filip Radenović, and Jiři Matas. Repeatability is not enough: Learning affine regions via discriminability. ECCV, 2018.
21. Jerome Revaud 等. R2D2: Reliable and repeatable detector and descriptor. NeurIPS, 2019.
22. Paul-Edouard Sarlin 等. SuperGlue: Learning feature matching with graph neural networks. CVPR, 2020.
23. Shi and Tomasi. Good features to track. CVPR, 1994.
24. Yan Shi 等. ClusterGNN: Cluster-based coarse-to-fine graph neural network for efficient feature matching. CVPR, 2022.
25. Jiaming Sun 等. LoFTR: Detector-free local feature matching with transformers. CVPR, 2021.
26. Shitao Tang 等. Quadtree attention for vision transformers. ICLR, 2022.
27. Prune Truong, Martin Danelljan, and Radu Timofte. GLU-Net: Global-local universal network for dense flow and correspondences. CVPR, 2020.
28. Prune Truong 等. Warp Consistency for Unsupervised Learning of Dense Correspondences. ICCV, 2021.
29. Prune Truong 等. PDC-Net+: Enhanced Probabilistic Dense Correspondence Network. TPAMI, 2023.
30. Michał Tyszkiewicz, Pascal Fua, and Eduard Trulls. DISK: Learning local features with policy gradient. NeurIPS, 2020.
31. Yannick Verdie 等. TILDE: A temporally invariant learned detector. CVPR, 2015.
32. Qing Wang 等. MatchFormer: Interleaving attention in transformers for feature matching. ACCV, 2022.
33. Xiaoming Zhao 等. ALIKE: Accurate and lightweight keypoint detection and descriptor extraction. IEEE TMM, 2022.
34. Xiaoming Zhao 等. ALIKED: A lighter keypoint and descriptor extraction network via deformable transformation. IEEE TIM, 2023.
