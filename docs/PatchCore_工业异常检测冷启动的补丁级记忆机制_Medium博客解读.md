# PatchCore：基于补丁级记忆机制重新思考冷启动工业异常检测

> **原文**：*PatchCore: Rethinking Cold-Start Industrial Anomaly Detection with Patch-Level Memory*  
> **作者**：Dong-Keon Kim（Medium，2026 年 1 月 5 日）  
> **论文出处**：[Towards Total Recall in Industrial Anomaly Detection (CVPR 2022)](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)  
> **关键词**：论文精读 · 计算机视觉 · 深度学习 · 异常检测 · 图像分割

*局部感知补丁特征与核心集（Coreset）记忆库如何在无需训练的情况下实现近乎完美的召回率*

---

## 1. 引言

### 1.1 简介

![图 1：MVTec AD 基准数据集示例](images/medium_fig_01.webp)

*图 1：MVTec 基准数据集示例。橙色边界表示异常区域真实分割标注的轮廓。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

本文研究了**冷启动工业异常检测（cold-start industrial anomaly detection）**问题——即模型必须仅使用正常（无缺陷）训练图像来检测并定位缺陷。作者提出了 **PatchCore**，一种**基于补丁级（patch-level）特征与记忆库的异常检测框架**，能够在保持计算高效的同时，在测试阶段最大化正常特征的覆盖范围。如图 1 所示，PatchCore 无需任何针对特定任务的训练或微调，即可实现最先进（SOTA）的异常检测与定位性能。

### 1.2 研究背景

计算机视觉领域传统的异常检测方法主要旨在**对正常数据分布进行建模**，并将偏离该分布的样本识别为异常。自编码器（Autoencoders）、高斯混合模型（GMM）以及基于 GAN 的方法通常通过重建误差或似然估计来检测异常。尽管这些方法在受控环境下有效，但在面对**工业图像数据**时往往表现不佳——工业场景中的异常可能极其细微且局部化，而正常样本的多样性又难以精确建模。研究者们提出了多种改进方案（如*结构约束*、*注意力机制*以及*师生网络框架*）以提升鲁棒性，但这些方法仍然**依赖训练过程，容易受到数据规模、超参数以及特定领域假设的影响**。

一种更新的范式是直接利用 **ImageNet 预训练卷积网络**，而无需将其适配到目标领域。例如 [SPADE](https://openaccess.thecvf.com/content_CVPR_2019/papers/Park_Semantic_Image_Synthesis_With_Spatially-Adaptive_Normalization_CVPR_2019_paper.pdf) 和 [PaDiM](https://link.springer.com/chapter/10.1007/978-3-030-68799-1_35) 等方法通过特征匹配或补丁级分布建模来实现免训练的异常检测，并取得了优异的性能。然而，这类方法也暴露出新的局限性：**深层特征偏向于 ImageNet 的语义信息**，高层表征提供的正常上下文信息有限，且庞大的记忆库会导致可扩展性与推理速度瓶颈。**PatchCore** 正是在这一范式下设计的，它通过强调中层补丁特征、提升正常特征覆盖率以及引入高效的核心集（coreset）记忆库压缩策略，明确地解决了上述缺陷。

---

## 2. 方法

![图 2：PatchCore 整体流程示意图](images/medium_fig_02.webp)

*图 2：PatchCore 整体架构简图。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

**PatchCore** 由三个紧密耦合的组件构成：**局部感知补丁级特征提取（locally aware patch-level feature extraction）**、**基于核心集的记忆库压缩（coreset-based memory bank reduction）**，以及**基于最近邻的异常评分与定位（nearest-neighbor-based anomaly scoring）**。整体流程如原论文图 2 所示。值得注意的是，PatchCore 以**免训练（training-free）**的方式运行，仅依赖预训练卷积主干网络与正常数据。

### 2.1 局部感知补丁特征（Locally Aware Patch Features）

**PatchCore** 从 ImageNet 预训练的卷积网络（如 ResNet 或 [WideResNet](https://arxiv.org/pdf/1605.07146)）中提取特征图。其核心设计选择之一是采用**中层特征层次结构（mid-level feature hierarchies）**，而非最深层——因为最深层特征已知会强烈偏向于语义物体类别。特征图中的每个空间位置都对应一个与输入图像感受野相关联的**补丁级表征**。

为了在保持空间分辨率的同时增强对微小空间错位的鲁棒性，PatchCore 引入了**局部邻域聚合（local neighborhood aggregation）**。对于位于空间位置 $(h, w)$ 的补丁，对其周围大小为 $p$ 的邻域内的特征进行聚合：

![邻域定义示意图](images/medium_fig_03.webp)

随后，局部感知的补丁表征计算如下：

![局部感知补丁特征聚合公式](images/medium_fig_04.webp)

其中 $f$ 表示自适应平均池化（adaptive average pooling）。

**这一聚合操作是本文的关键贡献之一**：它在不向网络更深层延伸的情况下扩大了感受野，从而**在保留细粒度异常敏感度的同时降低了 ImageNet 语义偏差**。相邻层次结构的补丁级特征经过空间对齐与融合后，所有正常样本的补丁表征都被存入统一的记忆库（memory bank）中。

### 2.2 基于核心集压缩的补丁特征记忆库（Coreset-Reduced Patch-Feature Memory Bank）

存储所有正常图像的补丁级特征会导致记忆库随数据集规模迅速膨胀，使朴素的最近邻搜索变得不切实际。为此，PatchCore 引入了**核心集下采样（coreset subsampling）**，在压缩记忆库的同时保留其对正常特征空间的覆盖能力。

记忆库压缩被形式化为一个**极小极大设施选址问题（minimax facility location problem）**，目标是寻找一个子集 $\mathcal{M}_C$，使其最好地近似原始记忆库 $\mathcal{M}$：

![极小极大设施选址优化目标公式](images/medium_fig_05.webp)

![图 3：不同采样方式对比](images/medium_fig_06.webp)

*图 3：采样方式对比。图中展示了从 (a) 多模态分布和 (b) 均匀分布采样的二维数据（蓝色）上，核心集采样（上排，红色）与随机下采样（下排，红色）的对比。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

由于精确求解该优化问题是计算不可行的，作者采用了**贪心近似算法**：迭代地选择距离当前已选子集最远的特征。为了进一步提高效率，PatchCore 应用了**随机线性投影（random linear projections）**，利用 Johnson–Lindenstrauss 引理在核心集选择过程中降低特征维度。如图 3 所示，该策略比随机下采样能更有效地保留正常特征分布的结构，实现了**记忆库大小数个数量级的压缩，同时性能损失微乎其微**。

### 2.3 基于 PatchCore 的异常检测（Anomaly Detection with PatchCore）

在推理阶段，PatchCore 提取测试图像的补丁级特征，并将其与压缩后的记忆库进行比对。对于每个测试补丁，计算其到最近正常邻居的距离，而**图像级异常得分（image-level anomaly score）**定义为所有补丁距离的最大值：

![图像级异常得分公式](images/medium_fig_07.webp)

为了增强鲁棒性，PatchCore 引入了**密度感知重加权（density-aware re-weighting）**机制，以考量最近正常邻居在特征空间中的孤立程度：

![密度感知重加权异常得分公式](images/medium_fig_08.webp)

这种重加权突出了远离密集正常区域的异常点，是**提升召回率的关键设计**。像素级异常定位则通过将补丁得分映射回其空间位置，再经过插值与高斯平滑处理，最终生成密集的异常热力图。

---

## 3. 实验

本节从多个维度评估 PatchCore：**图像级异常检测**、**像素级异常定位**、**计算效率**以及**有限训练数据下的鲁棒性**。实验设计贴近真实的工业质检场景，重点考察仅有正常数据可用的冷启动设定。除了广泛使用的 MVTec AD 基准外，作者还在更具针对性的工业数据集和非工业异常定位基准上评估了 PatchCore 的泛化能力。

### 3.1 数据集

实验评估涵盖三个具有互补特性的数据集：

* **MVTec Anomaly Detection (AD)**：本文的主要基准数据集，包含 **15 个工业类别**（涵盖纹理与物体），共计 **5,354 张图像**，其中测试集 **1,725 张**。训练集仅包含正常样本，测试集包含正常与异常图像，并提供**像素级真实标注掩码**。按照标准协议，图像被缩放并中心裁剪至固定分辨率（224 × 224 或 256 × 256）。
* **Magnetic Tile Defects (MTD)**：包含 **925 张无缺陷**和 **392 张异常**磁瓦图像，光照条件和图像尺寸变化较大。由于该数据集具有较高的**类内变异性**（与异常模式相似），因此极具挑战性。
* **Mini ShanghaiTech Campus (mSTC)**：ShanghaiTech Campus 数据集的下采样版本，用于视频帧中的**无监督异常定位**。图像缩放至 256 × 256，训练期间不使用任何异常监督信号。该数据集用于检验模型**在工业图像之外的跨领域迁移能力**。

#### 数据集下载（MVTec AD）

以下为 MVTec AD（v1）部分工业类别的单独压缩包，按需下载：

| 类别 | 下载链接 |
| --- | --- |
| grid | [grid.tar.xz](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/grid.tar.xz) |
| metal_nut | [metal_nut.tar.xz](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/metal_nut.tar.xz) |
| screw | [screw.tar.xz](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/screw.tar.xz) |
| tile | [tile.tar.xz](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/tile.tar.xz) |

#### 数据集下载（MVTec AD 2）

以下为 MVTec AD 2 各工业类别的单独压缩包，按需下载：

| 类别 | 下载链接 |
| --- | --- |
| can | [can.tar.gz](https://mvtec-datasets.com/datasets/mvtec_ad2/can.tar.gz) |
| fabric | [fabric.tar.gz](https://mvtec-datasets.com/datasets/mvtec_ad2/fabric.tar.gz) |
| fruit_jelly | [fruit_jelly.tar.gz](https://mvtec-datasets.com/datasets/mvtec_ad2/fruit_jelly.tar.gz) |
| rice | [rice.tar.gz](https://mvtec-datasets.com/datasets/mvtec_ad2/rice.tar.gz) |
| sheet_metal | [sheet_metal.tar.gz](https://mvtec-datasets.com/datasets/mvtec_ad2/sheet_metal.tar.gz) |
| walnuts | [walnuts.tar.gz](https://mvtec-datasets.com/datasets/mvtec_ad2/walnuts.tar.gz) |

> 提示：MVTec AD 2 与上文 15 类的 MVTec AD（v1）并非同一版本，图像分辨率与划分协议不同，跑通 PatchCore 基线时请勿混用两者的指标。

#### 数据集下载（MVTec LOCO AD）

以下为 MVTec LOCO AD 部分工业类别的单独压缩包，按需下载：

| 类别 | 下载链接 |
| --- | --- |
| screw_bag | [screw_bag.tar.xz](https://mvtec-datasets.com/datasets/mvtec_loco_anomaly_detection/screw_bag.tar.xz) |

### 3.2 模型配置

PatchCore 使用 **ImageNet 预训练卷积主干网络**实现，无需在目标数据集上进行任何微调。核心配置如下：

* **主干网络**：ResNet 与 WideResNet 变体。
* **特征层次**：主要采用**中层特征（如第 2 层和第 3 层）**。
* **补丁构建**：步长（stride）设为 1，邻域大小 $p = 3$。
* **记忆库压缩**：核心集下采样至原始记忆库大小的 **25%、10% 和 1%**。
* **推理方式**：除非另有说明，均采用精确最近邻搜索。

**值得注意的是，PatchCore 无需在目标数据集上进行训练**，因此推理速度与内存效率是设计中的关键考量因素。

### 3.3 对比方法

PatchCore 与多种主流的先进异常检测方法进行了对比，包括：

* **SPADE**（基于记忆库的深度特征对应）
* **PaDiM**（基于马氏距离的补丁分布建模）
* [**PatchSVDD**](https://openaccess.thecvf.com/content/ACCV2020/papers/Yi_Patch_SVDD_Patch-level_SVDD_for_Anomaly_Detection_and_Segmentation_ACCV_2020_paper.pdf)、[**DifferNet**](https://openaccess.thecvf.com/content/WACV2021/papers/Rudolph_Same_Same_but_DifferNet_Semi-Supervised_Defect_Detection_With_Normalizing_Flows_WACV_2021_paper.pdf) 以及其他基于重建或归一化流的基线方法。

在条件允许的情况下，作者通过使用相同的主干网络架构与预处理流程确保**公平对比**，并分别对**图像级检测**与**像素级定位**进行评测，以反映不同方法各自的优势。

### 3.4 评估指标

采用三个主要指标评估性能：

* **图像级 AUROC（Image-level AUROC）**：衡量基于异常得分区分异常图像与正常图像的能力。该指标在工业质检中至关重要，因为漏检缺陷样本可能带来高昂代价。
* **像素级 AUROC（Pixel-wise AUROC）**：独立评估每个像素的异常定位准确率，反映细粒度定位能力。
* **PRO（Per-Region Overlap，区域重叠度）**：一种基于区域的指标，结合连通分量衡量预测异常区域与真实异常区域之间的重叠程度。对于尺寸和形状多变的工业缺陷，PRO 尤为重要。

---

## 4. 实验结果

### 4.1 MVTec AD 上的异常检测性能

![表 1：MVTec AD 上的图像级异常检测性能（AUROC）](images/medium_fig_09.webp)

*表 1：MVTec AD 上的异常检测性能（AUROC）。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

![表 2：MVTec AD 上的异常分割性能（像素级 AUROC）](images/medium_fig_10.webp)

*表 2：MVTec AD 上的异常分割性能（像素级 AUROC）。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

![表 3：MVTec AD 上以 PRO 衡量的异常检测性能](images/medium_fig_11.webp)

*表 3：MVTec AD 上以 PRO [%] 衡量的异常检测性能。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

![表 4：PatchCore-1% 在更高分辨率、更大主干网络及集成模型下的表现](images/medium_fig_12.webp)

*表 4：PatchCore-1% 结合更高分辨率、更大主干网络与集成系统的性能。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

PatchCore 在 MVTec AD 上实现了**最先进的图像级异常检测性能**。如表 1 所示，PatchCore 的 **AUROC 高达 99.1%**，显著超越了 PaDiM 和 SPADE 等先前方法。在异常分割方面，无论是像素级 AUROC（**表 2**，***98.1*** 对比 PaDiM 的 97.5）还是 PRO 指标（**表 3**，***93.5*** 对比 92.1），该方法同样达到了 SOTA 水平。更重要的是，改进版本（PatchCore-1%）还可以应用于更高分辨率的图像（如 280/320 而非 224）以及集成系统，同时保持比默认配置更快的推理速度。**表 4** 的结果充分验证了所提核心集下采样方法的有效性。

这一成果在工业场景中极具影响力，因为**即使略微降低漏检率（false negatives）也能带来巨大的实际价值**。此外，PatchCore 在**所有类别上均表现稳定**，而非仅靠少数类别的提升拉高整体均值。

### 4.2 推理时间

![表 5：MVTec AD 上的单图平均推理时间](images/medium_fig_13.webp)

*表 5：MVTec AD 上的单图平均推理时间。注：括号内指标依次为（图像级 AUROC、像素级 AUROC、PRO 指标）。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

**表 5** 对比了 PatchCore 与 SPADE、PaDiM 的推理效率。即使不进行下采样，PatchCore 的推理速度也快于 SPADE 且精度更高。结合**核心集下采样**后，PatchCore 的**推理速度大幅提升**，达到与 PaDiM 相当甚至更快的水平，同时保持了更优的检测与定位性能。

作者还评估了近似最近邻搜索（IVFPQ）作为替代加速策略。尽管该方法能进一步缩短推理时间，但会导致检测性能明显下降。因此，**核心集下采样是更为有效且稳健的方案**，在速度与精度之间取得了最佳平衡。

### 4.3 消融实验

#### 局部感知补丁特征与网络层次

![图 4：局部感知与网络特征深度对检测性能的影响](images/medium_fig_14.webp)

*图 4：局部感知（邻域大小）与网络特征深度对检测性能的影响。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

**图 4** 的消融实验验证了局部邻域聚合的重要性。当邻域大小 $p = 3$ 时性能达到峰值，证实了**适度的局部上下文**对于精准的补丁级异常检测至关重要。额外实验表明，**中层特征层次结构优于浅层和深层**，印证了避免过度 ImageNet 语义偏差的设计选择。

#### 核心集下采样的重要性

![图 5：不同下采样方法的性能保持情况](images/medium_fig_15.webp)

*图 5：不同下采样器的性能保持对比。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

**图 5** 对比了贪心核心集下采样、随机下采样以及学习型代理表征。核心集选择在保持性能方面始终优于其他方法，在某些情况下甚至同时提升了检测与定位精度。作者还证明，核心集下采样显著提高了**记忆库利用率**——推理时几乎所有保留的特征都发挥了作用。相反，**通过增大步长（stride）来缩减记忆库会导致性能退化**，这凸显了保持空间分辨率的重要性。

#### 少样本（Low-shot）异常检测

![图 6：三项评估指标下的样本效率对比](images/medium_fig_16.webp)

*图 6：三项评估指标下的样本效率对比。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

如图 6 所示，PatchCore 展现出**卓越的样本效率**。仅使用 **20% 的正常训练数据**，PatchCore 即可达到甚至超越其他方法在全量数据集上的表现。即便在极端少样本场景（如仅 1–5 张训练样本）下，PatchCore 依然极具竞争力，**凸显了其在数据稀缺工业场景中的鲁棒性与实用价值**。

#### 其他基准测试上的评估

![表 6：mSTC 上的异常分割与 MTD 上的异常检测结果](images/medium_fig_17.webp)

*表 6：mSTC 上的异常分割与 MTD 上的异常检测结果。（[来源](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)）*

**表 6** 总结了在 **mSTC** 和 **MTD** 上的实验结果。在 mSTC 上，PatchCore 无需任何针对数据集的调优便实现了 SOTA 级异常定位性能，证明了其向非工业领域的强迁移能力。在 MTD 上，尽管该数据集类内变异性很高，PatchCore 仍略胜 DifferNet 一筹。这些结果表明，**PatchCore 的设计能够很好地泛化至传统刚性工业质检之外的任务**。

---

## 5. 总结

本文提出了 **PatchCore**——一种面向冷启动异常检测的免训练、基于记忆库的框架，在**性能、效率与可扩展性**之间实现了出色平衡。通过利用局部感知补丁级特征和核心集压缩记忆库，PatchCore **在最大化正常上下文覆盖的同时，有效缓解了 ImageNet 偏差与推理瓶颈**。大量实验证明，该方法在多个基准的图像级检测和像素级定位任务上均达到了 SOTA 水平，且在**少样本场景下的强劲表现**进一步彰显了其实际应用价值。

---

## 6. 评述（Review）

该论文为工业异常检测提供了一种**动机充分、设计精巧**的解决方案，系统性地克服了先前工作在方法论与工程实践上的局限。其核心洞察在于认识到：**当预训练特征与充分的正常上下文相结合时能够发挥巨大威力**，并提出了通过补丁级表征与核心集选择来保留这一上下文的原则性方法。实验评估全面而扎实，令人信服地展示了其在精度、推理效率与鲁棒性上的全面提升。

不过，PatchCore 对预训练表征的依赖也构成了其主要局限：最终性能受限于 ImageNet 特征的可迁移性，**尤其是在与自然图像差异较大的领域中**。尽管论文坦诚地指出了这一问题，但未来研究可以探索**将 PatchCore 与轻量级特征适配或自监督微调相结合的混合方法**。即便存在这一局限，PatchCore 仍是一项**极具实用价值与影响力的工作**，不仅对工业部署具有直接指导意义，也为后续研究奠定了坚实基础。

---

## 参考文献

* [Towards Total Recall in Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)
