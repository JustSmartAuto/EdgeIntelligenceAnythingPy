# 迈向工业异常检测的完全召回（Towards Total Recall in Industrial Anomaly Detection）

> **作者**：Karsten Roth（图宾根大学）、Latha Pemula、Joaquin Zepeda、Bernhard Schölkopf、Thomas Brox、Peter Gehler（Amazon AWS）  
> **论文编号**：arXiv:2106.08265v2 [cs.CV] 2022 年 5 月 5 日（CVPR 2022）  
> **开源代码**：[github.com/amazon-research/patchcore-inspection](https://github.com/amazon-research/patchcore-inspection)  
> *注：本工作在 Amazon AWS 研究实习期间完成。*

---

## 摘要

在大规模工业制造中，识别缺陷零部件是一项至关重要的环节。本文重点解决其中的**冷启动问题（cold-start problem）**：仅利用正常（无缺陷）样本图像来拟合模型。尽管可以针对每个类别手工设计方案，但我们的目标是构建能够在多种不同任务上同时自动表现优异的系统。目前性能最佳的方法通常将 ImageNet 预训练模型的嵌入特征与异常检测模型相结合。

本文沿着这一研究路线进一步拓展，提出了 **PatchCore**，其核心是使用一个具有最大代表性的正常补丁特征记忆库（memory bank）。PatchCore 在提供极具竞争力的推理速度的同时，在异常检测与定位两项任务上均取得了最先进（SOTA）的性能。在极具挑战性且被广泛使用的 **MVTec AD** 基准测试中，PatchCore 取得了高达 **99.6%** 的图像级异常检测 AUROC 分数，相比次优竞争对手将错误率降低了一半以上。此外，我们还在另外两个数据集上报告了具有竞争力的结果，并在少样本（few-shot）场景下同样取得了优异表现。

---

## 1. 引言

![图 1：MVTec 基准数据集示例与 PatchCore 分割结果](images/paper_fig_01.png)

*图 1：MVTec 基准数据集示例。图像上叠加了 PatchCore 的分割结果。橙色边界表示异常区域真实分割标注的轮廓，涵盖破碎玻璃、划痕、烧蚀或结构变化等异常（以蓝橙渐变热力图显示）。*

识别图像中异常模式的能力深深植根于人类认知之中。人类仅见过少量正常样本后，就能区分数据中预期的正常变化与异常离群点。本文致力于解决这一问题的计算版本——面向工业图像数据视觉质检的**冷启动（cold-start）**[^1]异常检测。在许多工业场景中，获取正常样本图像非常容易，但要以穷举方式定义和收集所有预期缺陷变体则既昂贵又复杂。

[^1]: 通常也称为单类分类（One-Class Classification, OCC）。

该任务自然可以被建模为分布外（out-of-distribution）检测问题，即模型需要区分来自训练数据分布的样本与分布支撑集之外的样本。工业视觉缺陷分类尤其困难，因为缺陷既可能是极其细微的变化（如细小划痕），也可能是较大的结构性缺陷（如缺失零部件）[5]。图 1 展示了 MVTec AD 基准中的部分示例以及本文所提方法的分割结果。

现有的冷启动工业视觉异常检测方法主要依赖于通过自编码器 [44, 36, 12]、生成对抗网络（GANs）[2, 39, 43] 或其他无监督域适应方法 [56, 42] 来学习正常数据分布模型。近期，文献 [4, 10] 提出直接利用 ImageNet 分类任务学到的通用深度表征，而无需针对目标分布进行适配。尽管缺乏针对性适配，这类模型依然展现出强大的异常检测性能，甚至能够实现可靠的空间缺陷定位。

这类技术背后的核心原理是在测试样本与正常样本之间进行特征匹配，并充分利用深度特征表征的多尺度特性：高分辨率特征负责捕捉细微、细粒度的缺陷分割，而更高抽象层次的特征则用于覆盖结构性偏差与整图级异常检测。然而，这种非自适应方法存在固有缺陷：在更高抽象层次上的匹配置信度有限——来自 ImageNet 训练的高层抽象特征与工业环境所需的抽象特征契合度很低。此外，这些方法在测试时可利用的正常上下文信息，实际上受限于可提取的高层特征表征数量较少。

为此，本文提出 **PatchCore** 作为一种有效的解决方案，通过以下三点克服上述局限：（1）最大化测试时可用的正常信息；（2）降低对 ImageNet 类别的偏差；（3）保持高推理速度。基于“只要图像中有一个补丁异常即可判定该图像异常”这一事实 [56, 14]，PatchCore 利用**局部聚合的中层特征补丁**来实现目标。使用中层网络补丁特征使 PatchCore 能够在高分辨率下运行，同时将对 ImageNet 类别的偏差降至最低；而在局部邻域内进行特征聚合则确保保留了足够的空间上下文。这构建了一个庞大的记忆库，使 PatchCore 在测试时能够充分利用可用的正常上下文。

最后，为了满足实际工业部署需求，PatchCore 还引入了针对正常特征记忆库的**贪心核心集下采样（greedy coreset subsampling）**[1]，作为关键组件既减少了所提取补丁级记忆库中的冗余，又显著降低了存储开销与推理时间，使 PatchCore 对真实工业应用极具吸引力。

在多样化的 **MVTec AD** [5] 以及专门的 **Magnetic Tile Defects (MTD)** [26] 工业异常检测基准上进行的大量实验，充分展示了 PatchCore 在工业异常检测中的强大能力。它在 MVTec AD 和 MTD 上均取得了 SOTA 级图像级检测分数，在 MVTec AD 上接近完美（AUROC 高达 **99.6%**），将先前方法的检测错误率降低了一半以上，同时也实现了 SOTA 级工业异常定位性能。PatchCore 在取得这些成果的同时，无需在目标数据集上进行训练即可保持极快的推理速度，非常适合实际工业异常检测应用。此外，进一步实验表明 PatchCore 具有极高的样本效率，仅使用一小部分正常训练数据即可达到现有异常检测方法的性能。

---

## 2. 相关工作

大多数异常检测模型依赖于学习正常数据固有的表征。例如，可以通过自编码器模型 [44] 实现。为了更好地估计正常特征分布，研究者们提出了多种扩展：基于高斯混合模型 [60]、生成对抗训练目标 [39, 2, 43]、对预定义物理增强的不变性 [25]、隐特征对重建再引入的鲁棒性 [29]、原型记忆库 [21]、注意力引导 [52]、结构性目标函数 [59, 7] 以及受约束的表征空间 [38]。其他无监督表征学习方法同样适用，例如 GANs [13]、预测预定义几何变换 [20] 或归一化流（normalizing flows）[42]。获得正常表征与测试样本表征后，异常检测可通过重建误差 [44]、到 $k$ 个最近邻的距离 [18]，或在这些特征之上微调单类分类模型（如 OC-SVM [46] 或 SVDD [50, 56]）来完成。对于大多数方法而言，异常定位自然地基于像素级重建误差实现，而基于显著性的方法（如 GradCAM [47] 或 XRAI [28]）也可用于异常分割 [52, 42, 45]。

**工业异常检测**。尽管通过学习正常表征进行通用异常检测的文献浩如烟海，但工业图像数据具有其独特挑战 [5]。近期始于 [4] 的研究表明，直接使用在大型外部自然图像数据集（如 ImageNet [16]）上预训练的模型而无需任何针对性适配，即可获得 SOTA 级检测性能。这催生了一系列更好地复用预训练特征的工业异常检测方法，例如 **SPADE** [10] 利用包含多层级特征的记忆库，实现了细粒度的基于 kNN [18] 的异常分割与图像级异常检测。类似地，[14] 提出了 **PaDiM**，采用局部受限的词袋特征方法 [8]，估计每个补丁位置的特征分布矩（均值与协方差），以计算补丁级马氏距离（Mahalanobis distance）[33]；这与 [40] 在整图上的研究思路相近。为了更好地应对自然图像预训练与工业图像数据之间的分布偏移，后续也可进行特征适配，例如师生知识蒸馏 [24]（如 [6, 45]）或在预训练特征之上训练归一化流 [17, 30, 42]。

PatchCore 的具体组件与 SPADE 和 PaDiM 最为相关：
- **SPADE** 利用从预训练主干网络提取的正常特征记忆库，并对图像级和像素级异常检测采用分离的处理方式。PatchCore 同样使用记忆库，但引入了**邻域感知的补丁级特征**，通过保留更多正常上下文和更契合的归纳偏置来获得更高性能；此外，通过核心集下采样在提升性能的同时确保低推理成本。
- **核心集（Coresets）** 长期应用于基础 kNN、kMeans [22] 及混合模型 [19] 中，通过寻找最能近似原集合结构的子集，以显著降低的开销实现近似求解 [1, 9]。近年来，核心集方法也被引入深度学习领域，如网络剪枝 [34]、主动学习 [48]，以及提高小批量数据有效覆盖率以改进 GAN 训练 [49] 或度量学习表征 [41]。后三者成功采用了贪心核心集选择机制；由于我们的目标是近似记忆库特征空间的覆盖度，PatchCore 同样采用了贪心核心集机制。
- 最后，我们在图像级异常检测与异常分割上均采用补丁级方法，与 **PaDiM** 提升异常检测灵敏度的目标相近。但 PaDiM 将补丁级异常检测局限于每个补丁位置特定的马氏距离，而 PatchCore 构建了一个所有测试补丁均可平等访问的高效补丁特征记忆库。因此，PatchCore 对图像对齐的依赖更低，能够利用大得多的正常上下文进行异常估计，且与 PaDiM 不同，训练和测试时的输入图像无需保持相同尺寸。此外，PatchCore 利用局部感知补丁特征得分来兼顾局部空间变化并减少对 ImageNet 类别的偏差。

---

## 3. 方法

![图 2：PatchCore 总体架构图](images/paper_fig_02.png)

*图 2：PatchCore 总体概览。正常样本被分解为一个邻域感知的补丁级特征记忆库。为了减少冗余和推理时间，通过贪心核心集下采样对该记忆库进行压缩。在测试时，只要图像中至少有一个补丁被判为异常，整张图像即被归类为异常；通过对每个补丁特征打分生成像素级异常分割图。*

PatchCore 方法由以下几个部分依次组成：聚合到记忆库中的局部补丁特征（§3.1）、用于提升效率的核心集压缩方法（§3.2），以及最终得出检测与定位决策的完整算法（§3.3）。

### 3.1 局部感知补丁特征

我们用 $\mathcal{X}_N$ 表示训练时可用的所有正常图像集合（$\forall x \in \mathcal{X}_N: y_x = 0$），其中 $y_x \in \{0, 1\}$ 表示图像 $x$ 是正常（$0$）还是异常（$1$）。相应地，定义 $\mathcal{X}_T$ 为测试时提供的样本集合，满足 $\forall x \in \mathcal{X}_T: y_x \in \{0, 1\}$。

沿用 [4, 10, 14] 的做法，PatchCore 使用在 ImageNet 上预训练的网络 $\phi$。由于特定网络层次的特征起着重要作用，我们用 $\phi_{i,j} = \phi_j(x_i)$ 表示图像 $x_i \in \mathcal{X}$ 在预训练网络 $\phi$ 第 $j$ 层的特征。除非另有说明，与现有文献一致，$j$ 索引 ResNet 类架构 [23]（如 ResNet-50 或 WideResNet-50 [57]）的特征图，$j \in \{1, 2, 3, 4\}$ 分别表示对应空间分辨率残差块的最终输出。

一种特征表征选择是使用网络特征层次的最后一层（如 [4, 10]），但这会带来两个问题：首先，它丢失了更局部化的正常信息 [14]，而测试时遇到的异常类型事先未知，这对下游异常检测性能不利；其次，ImageNet 预训练网络中非常深层、抽象的特征偏向于自然图像分类任务，与冷启动工业异常检测任务及当前评估数据的重叠度很低。

因此，我们提出使用由**中间层/中层特征表征**组成的补丁级特征记忆库 $\mathcal{M}$，以充分利用训练上下文，同时避免特征过于泛化或过度偏向 ImageNet 分类。对于 ResNet 类架构，这通常指 $j \in [2, 3]$。

为形式化补丁表征，假设特征图 $\phi_{i,j} \in \mathbb{R}^{c^* \times h^* \times w^*}$ 是一个三维张量，深度为 $c^*$、高度为 $h^*$、宽度为 $w^*$。用 $\phi_{i,j}(h, w) = \phi_j(x_i, h, w) \in \mathbb{R}^{c^*}$ 表示位于空间位置 $h \in \{1, \ldots, h^*\}$、$w \in \{1, \ldots, w^*\}$ 的 $c^*$ 维特征切片。由于每个 $\phi_{i,j}$ 的感受野大于 1，它实际上对应图像补丁级的特征表征。理想情况下，每个补丁表征应具有足够大的感受野，以涵盖有意义的异常上下文并对局部空间变化保持鲁棒。虽然可以通过带步长池化或深入网络更深层来扩大感受野，但这会使补丁特征更加偏向 ImageNet、降低对当前异常检测任务的相关性，同时增加训练开销并降低有效特征图分辨率。

这促使我们在构建每个补丁级特征表征时采用**局部邻域聚合**，以在不损失空间分辨率和特征图可用性的前提下扩大感受野并增强对微小空间偏移的鲁棒性。具体而言，我们将 $\phi_{i,j}(h, w)$ 的记号扩展至奇数补丁尺寸 $p$（对应所考虑的邻域大小），纳入邻域内的特征向量：

$$
\mathcal{N}_p^{(h,w)} = \left\{ (a, b) \;\middle|\; a \in [h - \lfloor p/2 \rfloor, \ldots, h + \lfloor p/2 \rfloor],\; b \in [w - \lfloor p/2 \rfloor, \ldots, w + \lfloor p/2 \rfloor] \right\} \tag{1}
$$

位置 $(h, w)$ 处的局部感知特征定义为：

$$
\phi_{i,j}\!\left(\mathcal{N}_p^{(h,w)}\right) = f_{\text{agg}}\!\left(\left\{ \phi_{i,j}(a, b) \;\middle|\; (a, b) \in \mathcal{N}_p^{(h,w)} \right\}\right) \tag{2}
$$

其中 $f_{\text{agg}}$ 是邻域 $\mathcal{N}_p^{(h,w)}$ 内特征向量的聚合函数。在 PatchCore 中，我们采用**自适应平均池化（adaptive average pooling）**。这类似于对每个特征图进行局部平滑，在 $(h, w)$ 处生成预定义维度 $d$ 的单一表征；对所有 $h \in \{1, \ldots, h^*\}$ 和 $w \in \{1, \ldots, w^*\}$ 执行该操作，从而保持特征图分辨率不变。对于特征图张量 $\phi_{i,j}$，其局部感知补丁特征集合 $\mathcal{P}_{s,p}(\phi_{i,j})$ 定义为：

$$
\mathcal{P}_{s,p}(\phi_{i,j}) = \left\{ \phi_{i,j}\!\left(\mathcal{N}_p^{(h,w)}\right) \;\middle|\; h, w \bmod s = 0,\; h < h^*,\; w < w^*,\; h, w \in \mathbb{N} \right\} \tag{3}
$$

其中 $s$ 为可选的步长参数，除 §4.4.2 中的消融实验外均设为 $s = 1$。

经验上，与 [10, 14] 类似，聚合多个特征层次能带来收益。然而，为了保持特征的通用性与空间分辨率，PatchCore 仅使用两个中间特征层次 $j$ 和 $j+1$。具体做法是计算 $\mathcal{P}_{s,p}(\phi_{i,j+1})$，通过双线性插值缩放使其与 $\mathcal{P}_{s,p}(\phi_{i,j})$ 尺寸一致，然后将每个元素与最低使用层次（即最高分辨率）对应的补丁特征聚合。

最终，对于所有正常训练样本 $x_i \in \mathcal{X}_N$，PatchCore 的记忆库 $\mathcal{M}$ 定义为：

$$
\mathcal{M} = \bigcup_{x_i \in \mathcal{X}_N} \mathcal{P}_{s,p}\!\left(\phi_j(x_i)\right) \tag{4}
$$

### 3.2 基于核心集压缩的补丁特征记忆库

![图 3a：多模态分布下的核心集与随机下采样对比](images/paper_fig_03.png)
*(a) 多模态分布*

![图 3b：均匀分布下的核心集与随机下采样对比](images/paper_fig_04.png)
*(b) 均匀分布*

*图 3：对比核心集采样（上排，红色）与随机下采样（下排，红色）在从 (a) 多模态分布和 (b) 均匀分布采样的二维数据（蓝色）上的表现。直观可见，核心集下采样能更好地近似空间支撑集；而随机下采样在多模态情况下会遗漏簇，在均匀分布下则不够均匀。*

随着 $\mathcal{X}_N$ 规模增大，$\mathcal{M}$ 会变得极其庞大，导致评估新测试数据的推理时间和所需存储空间急剧增加。SPADE [10] 在异常分割中也注意到了这一问题（它同时使用低层和高层特征图）。受限于计算开销，SPADE 在像素级异常检测前必须依赖基于整图深层特征（最后一层特征图全局平均）的较弱图像级异常检测进行特征图预筛选，这引入了低分辨率且偏向 ImageNet 的表征，可能损害检测与定位性能。

通过使 $\mathcal{M}$ 在更大图像尺寸和样本数量下依然可高效检索，就能让基于补丁的比对同时惠及异常检测与分割。这要求保留 $\mathcal{M}$ 中编码的正常特征覆盖度。遗憾的是，随机下采样（尤其是数个数量级的下采样）会丢失 $\mathcal{M}$ 中大量正常特征覆盖信息（见 §4.4.2 实验）。本文采用**核心集下采样机制**来压缩 $\mathcal{M}$，在大幅降低推理时间的同时保持性能。

概念上，核心集选择旨在寻找子集 $\mathcal{S} \subset \mathcal{A}$，使得在 $\mathcal{A}$ 上的问题解能够被 $\mathcal{S}$ 上的解以最接近且更快的方式近似 [1]。由于 PatchCore 使用最近邻计算（见下一节），我们采用**极小极大设施选址（minimax facility location）核心集选择**（如 [48, 49]），以确保 $\mathcal{M}$ 的核心集 $\mathcal{M}_C$ 在补丁级特征空间中具有与原始记忆库 $\mathcal{M}$ 近似相同的覆盖度：

$$
\mathcal{M}_C^* = \argmin_{\mathcal{M}_C \subset \mathcal{M}} \max_{m \in \mathcal{M}} \min_{n \in \mathcal{M}_C} \|m - n\|_2 \tag{5}
$$

精确求解 $\mathcal{M}_C^*$ 是 NP-Hard 问题 [54]，因此我们采用 [48] 提出的迭代贪心近似算法。为进一步缩短核心集选择时间，我们沿用 [49] 的方法，借助 Johnson–Lindenstrauss 定理 [11] 通过随机线性投影 $\psi: \mathbb{R}^d \to \mathbb{R}^{d^*}$（$d^* < d$）降低元素 $m \in \mathcal{M}$ 的维度。记忆库压缩流程总结于**算法 1**。记号上，我们用 $\text{PatchCore-}n\%$ 表示原始记忆库下采样至 $n\%$（例如 $\text{PatchCore-}1\%$ 表示将 $\mathcal{M}$ 压缩 100 倍）。图 3 直观展示了贪心核心集下采样与随机选择在空间覆盖上的差异。

**算法 1：PatchCore 记忆库构建与核心集下采样**

```text
输入：预训练网络 φ，特征层次 j，正常数据 X_N，步长 s，补丁大小 p，
      核心集目标大小 l，随机线性投影 ψ
输出：补丁级特征记忆库 M

1. M ← {}
2. for x_i ∈ X_N do
3.     M ← M ∪ P_{s,p}(φ_j(x_i))
4. end for
5. /* 应用贪心核心集选择 */
6. M_C ← {}
7. for i ∈ [0, ..., l - 1] do
8.     m_i ← argmax_{m ∈ M - M_C} min_{n ∈ M_C} ||ψ(m) - ψ(n)||_2
9.     M_C ← M_C ∪ {m_i}
10. end for
11. M ← M_C
```

### 3.3 基于 PatchCore 的异常检测

拥有正常补丁特征记忆库 $\mathcal{M}$ 后，对于测试图像 $x^{\text{test}}$，我们通过其补丁集合 $\mathcal{P}(x^{\text{test}}) = \mathcal{P}_{s,p}(\phi_j(x^{\text{test}}))$ 中各测试补丁特征到 $\mathcal{M}$ 中各自最近邻 $m^*$ 的最大距离得分 $s^*$ 来估计图像级异常得分 $s \in \mathbb{R}$：

$$
\begin{aligned}
m^{\text{test},*}, m^* &= \argmax_{m^{\text{test}} \in \mathcal{P}(x^{\text{test}})} \argmin_{m \in \mathcal{M}} \|m^{\text{test}} - m\|_2 \\
s^* &= \|m^{\text{test},*} - m^*\|_2
\end{aligned} \tag{6}
$$

为获得最终异常得分 $s$，我们对 $s^*$ 引入权重 $w$ 以考量邻近补丁的行为：如果记忆库中距离异常候选 $m^{\text{test},*}$ 最近的特征 $m^*$ 本身也远离其他邻近正常样本（即它本身就是一个罕见的正常样本），则提高异常得分：

$$
s = \left(1 - \frac{\exp\|m^{\text{test},*} - m^*\|_2}{\sum_{m \in \mathcal{N}_b(m^*)} \exp\|m^{\text{test},*} - m\|_2}\right) \cdot s^* \tag{7}
$$

其中 $\mathcal{N}_b(m^*)$ 表示记忆库 $\mathcal{M}$ 中距离 $m^*$ 最近的 $b$ 个补丁特征。我们发现这种重加权比单纯使用最大补丁距离更具鲁棒性。

获得 $s$ 后，异常分割图可直接导出：公式 (7) 计算图像级异常得分时已通过 $\argmax$ 计算了每个补丁的异常得分；与 [14] 类似，只需根据各自空间位置重新对齐这些补丁异常得分即可得到分割图。为匹配原始输入分辨率，我们通过双线性插值上采样，并使用核宽 $\sigma = 4$ 的高斯滤波器进行平滑（未对该超参数做专门调优）。

---

## 4. 实验

### 4.1 实验细节

**表 1：MVTec AD [5] 上的异常检测性能（AUROC）。** $\text{PaDiM}^*$ 表示 [14] 中针对特定问题选择主干网络的结果。误分类总数是在 F1 最优阈值下假阳性与假阴性预测之和（因无竞争方法的逐样本异常得分，仅统计了 PatchCore）。

| 指标 | SPADE [10] | PatchSVDD [56] | DifferNet [42] | PaDiM [14] | Mah.AD [40] | $\text{PaDiM}^*$ [14] | $\text{PatchCore-25\%}$ | $\text{PatchCore-10\%}$ | $\text{PatchCore-1\%}$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AUROC $\uparrow$ | 85.5 | 92.1 | 94.9 | 95.3 | 95.8 | 97.9 | **99.1** | 99.0 | 99.0 |
| Error $\downarrow$ | 14.5 | 7.9 | 5.1 | 4.7 | 4.2 | 2.1 | **0.9** | 1.0 | 1.0 |
| 误分类数 $\downarrow$ | - | - | - | - | - | - | **42** | 47 | 49 |

**表 2：MVTec AD [5] 上的异常分割性能（像素级 AUROC）。**

| 指标 | $\text{AE}_{\text{SSIM}}$ [5] | $\gamma$-VAE + grad. [15] | CAVGA-Rw [52] | PatchSVDD [56] | SPADE [10] | PaDiM [14] | $\text{PatchCore-25\%}$ | $\text{PatchCore-10\%}$ | $\text{PatchCore-1\%}$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AUROC $\uparrow$ | 87 | 88.8 | 89 | 95.7 | 96.0 | 97.5 | **98.1** | **98.1** | 98.0 |
| Error $\downarrow$ | 13 | 11.2 | 11 | 4.3 | 4.0 | 2.5 | **1.9** | **1.9** | 2.0 |

**表 3：MVTec AD [5] 上以 PRO [%] [5, 10] 衡量的异常检测性能。**

| 指标 | $\text{AE}_{\text{SSIM}}$ [5] | Student [6] | SPADE [10] | PaDiM [14] | $\text{PatchCore-25\%}$ | $\text{PatchCore-10\%}$ | $\text{PatchCore-1\%}$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PRO $\uparrow$ | 69.4 | 85.7 | 91.7 | 92.1 | 93.4 | **93.5** | 93.1 |
| Error $\downarrow$ | 30.6 | 14.3 | 8.3 | 7.9 | 6.6 | **6.5** | 6.9 |

**表 4：$\text{PatchCore-1\%}$ 结合更高分辨率、更大主干网络及集成系统的表现。** 核心集下采样使模型能够采用计算更密集的配置，同时仍保持快速推理。

| 配置 / 指标 | AUROC | pwAUROC | PRO |
| --- | :---: | :---: | :---: |
| **DenseN-201 & RNext-101 & WRN-101 (2+3)，图像尺寸 320** | | | |
| Score $\uparrow$ | **99.6** | 98.2 | 94.9 |
| Error $\downarrow$ | **0.4** | 1.8 | 5.6 |
| **WRN-101 (2+3)，图像尺寸 280** | | | |
| Score $\uparrow$ | 99.4 | 98.2 | 94.4 |
| Error $\downarrow$ | 0.6 | 1.8 | 5.6 |
| **WRN-101 (1+2+3)，图像尺寸 280** | | | |
| Score $\uparrow$ | 99.2 | **98.4** | **95.0** |
| Error $\downarrow$ | 0.8 | **1.6** | **5.0** |

**表 5：MVTec AD 上的单图平均推理时间。** 括号内分数依次为（图像级 AUROC，像素级 AUROC，PRO 指标）。

| 方法 | $\text{PatchCore-100\%}$ | $\text{PatchCore-10\%}$ | $\text{PatchCore-1\%}$ |
| --- | :---: | :---: | :---: |
| 分数 | (99.1, 98.0, 93.3) | (99.0, 98.1, 93.5) | (99.0, 98.0, 93.1) |
| 时间 (s) | 0.60 | 0.22 | **0.17** |

| 方法 | $\text{PatchCore-100\%}$ + IVFPQ | SPADE | PaDiM |
| --- | :---: | :---: | :---: |
| 分数 | (98.0, 97.9, 93.0) | (85.3, 96.6, 91.5) | (95.4, 97.3, 91.8) |
| 时间 (s) | 0.20 | 0.66 | 0.19 |

**数据集**：为研究工业异常检测性能，大多数实验在 **MVTec AD** [5] 基准上进行。MVTec AD 包含 15 个子数据集，共 5,354 张图像，其中测试集 1,725 张。每个子数据集划分为仅含正常样本的训练集和包含正常与多种缺陷类型异常样本及像素级真实掩码的测试集。与 [10, 14, 56] 一致，图像分别缩放并中心裁剪至 $256 \times 256$ 和 $224 \times 224$。不使用数据增强，因为这需要关于类别保持变换的先验知识。

我们还在更专门的工业任务 **Magnetic Tile Defects (MTD)** [26]（如 [42] 所用）上进行了测试，包含 925 张无缺陷和 392 张异常磁瓦图像，光照和图像尺寸变化多样。与 [42] 相同，20% 的无缺陷图像用于测试，其余用于冷启动训练。

最后，为展示 PatchCore 在非工业图像上的适用性，我们在 **Mini ShanghaiTech Campus (mSTC)**（如 [52, 14]）上评估冷启动异常定位。mSTC 是原始 STC 数据集 [32] 的下采样版本（每 5 帧取 1 帧），包含 12 个不同场景的行人视频；训练集为正常行为，测试集包含打斗、骑车等异常行为。遵循既有协议 [52, 14]，不使用异常监督，图像缩放至 $256 \times 256$。

**评估指标**：图像级异常检测采用基于异常得分的受试者工作特征曲线下面积（AUROC），在 MVTec 上计算类别平均 AUROC [2, 10, 14]。分割性能同时采用像素级 AUROC 和 PRO 指标 [6]。PRO 指标考量连通异常分量的重叠与召回，能更好地反映 MVTec AD 中尺寸各异的异常（详见 [6]）。

### 4.2 MVTec AD 上的异常检测结果

![图 4：局部感知与网络特征深度对检测性能的影响](images/paper_fig_05.png)

*图 4：局部感知（邻域大小）与网络特征深度对检测性能的影响。PRO 指标结果见附录。*

MVTec 上的图像级异常检测结果见表 1。我们报告了 PatchCore 在不同记忆库下采样比例（25%、10% 和 1%）下的表现。在所有情况下，PatchCore 均取得了显著更高的平均图像级异常检测性能，且在所有子数据集上均保持稳定高分（详见附录 B）。值得注意的是，将错误率从 2.1%（PaDiM）降至 0.9%（$\text{PatchCore-25\%}$）意味着**错误率降低了 57%**——在工业质检中这是极为显著的实质提升。在 MVTec 的 F1 最优阈值下，1,725 张测试图像中仅有 **42 张**分类错误，且三分之一的类别达到 100% 完美分类。附录 B 还表明，无论在 F1 最优工作点还是 100% 召回率下，PatchCore 的分类错误数均低于 SPADE 和 PaDiM（误分类图像少于 50 张）。

此外，PatchCore 在异常分割上也达到了 SOTA，无论是像素级 AUROC（表 2，98.1 对比 PaDiM 的 97.5）还是 PRO 指标（表 3，93.5 对比 92.1）。图 1 中的分割示例直观展示了其精准的异常定位能力。

得益于核心集下采样的高效性，我们可以将 $\text{PatchCore-1\%}$ 应用于更高分辨率图像（如 280/320 而非 224）以及集成系统，同时推理时间仍低于默认分辨率下的 $\text{PatchCore-10\%}$。如表 4 所示，这进一步大幅提升了图像级和像素级异常检测性能，部分指标将错误率再次减半（例如图像级 AUROC 错误率从 $1\% \to 0.4\%$）。

### 4.3 推理时间

表 5 报告了推理时间对比（实现细节见附录 A），其中 SPADE [10] 和 PaDiM [14] 均使用 WideResNet50 并在 GPU 上尽可能加速复现，计时包含主干网络前向传播。未下采样的 $\text{PatchCore-100\%}$ 联合图像级与像素级检测的推理时间已低于 SPADE 且精度更高。经过核心集下采样后，PatchCore 进一步提速，推理时间甚至低于 PaDiM，同时保持 SOTA 检测与分割性能。

我们还考察了将近似最近邻搜索（IVFPQ [27]）作为正交加速手段应用于 $\text{PatchCore-100\%}$。结果发现其图像级异常检测性能有所下降，且推理时间仍高于 $\text{PatchCore-1\%}$（尽管如此仍优于其他方法）。将核心集与近似最近邻结合可进一步降低推理时间，支持扩展至超大规模数据集。

### 4.4 消融实验

本节报告局部感知补丁特征与核心集压缩方法的消融实验。补充材料还验证了不同主干网络下的一致性（§C.2）、更高图像分辨率下的可扩展性（§C.3）以及残余误分类的定性分析（§C.4）。

#### 4.4.1 局部感知补丁特征与特征层次

![图 5：不同下采样方法的性能保持对比](images/paper_fig_06.png)

*图 5：不同下采样器的性能保持对比（PRO 指标结果见附录）。*

![图 6a：少样本图像级 AUROC 对比](images/paper_fig_07.png)
![图 6b：少样本像素级 AUROC 对比](images/paper_fig_08.png)
![图 6c：少样本 PRO 指标对比](images/paper_fig_09.png)

*图 6：PatchCore 展现出显著高于竞争对手的样本效率，仅用一小部分正常训练数据即可达到先前 SOTA 水平。注：为公平对比，PaDiM 和 SPADE 均使用 WideResNet50 复现。*

我们通过改变公式 (1) 中的邻域大小来评估局部感知补丁特征（§3.1）的重要性。图 4 上半部分显示，在局部细节与全局上下文之间存在明显最优值，从而验证了 $p = 3$ 的选择。虽然深入网络更深层也能获得更大全局上下文（如 [10, 14]），但代价是分辨率降低与更严重的 ImageNet 类别偏差（§3.1）。将 WideResNet50 前三个残差块编号为 1–3，图 4 下半部分再次凸显了高局部性、全局上下文与 ImageNet 偏差之间的最佳平衡：仅用第 2 层特征即可达到 SOTA，而结合第 2+3 层（默认配置）能进一步提升性能。

#### 4.4.2 核心集下采样的重要性

图 5 对比了不同的记忆库 $\mathcal{M}$ 下采样方法：贪心核心集选择、随机下采样以及学习一组与目标下采样比例 $p_{\text{target}}$ 对应的基代理向量（basis proxies）。对于后者，我们采样 $p_i \in \mathcal{P} \subset \mathbb{R}^d$（$|\mathcal{P}| = p_{\text{target}} \cdot |\mathcal{M}|$），并最小化基重建目标：

$$
\mathcal{L}_{\text{rec}}(m_i) = \left\| m_i - \sum_{p_k \in \mathcal{P}} \frac{e^{\|m_i - p_k\|_2}}{\sum_{p_j \in \mathcal{P}} e^{\|m_i - p_j\|_2}} p_k \right\|_2^2 \tag{8}
$$

以找到最能描述记忆库 $\mathcal{M}$ 的 $N$ 个代理向量。图 5 表明，基于核心集的下采样显著优于其他方案：将记忆库压缩两个数量级后的性能与未下采样版本相当。此外，下采样后的记忆库冗余度大幅降低：我们统计了测试时实际被用到的记忆库样本比例，未下采样时不足 **30%**，而核心集下采样至 1% 后该比例跃升至近 **95%**。在某些下采样区间（50% 至 10%），联合检测与定位性能甚至略高于未下采样的 PatchCore。最后，通过增大步长（公式 (3)）来缩减记忆库会因分辨率上下文减少而导致性能退化：$s = 2$ 时图像级 AUROC 降至 97.6%，$s = 3$ 时降至 96.8%。

### 4.5 少样本（Low-shot）异常检测

正常数据有限的场景在真实工业质检中极具现实意义。我们将训练样本数从 1 张（占总正常训练数据的 0.4%）变化至 50 张（21%），并与相同主干网络（WideResNet50）复现的 SPADE [10] 和 PaDiM [14] 对比（结果见图 6，详细数值见附录 §C.1）。仅使用五分之一的正常训练数据，PatchCore 即可达到先前 SOTA 性能。与 [42] 中的 16-shot 实验相比，PatchCore 也优于其在预训练特征之上适配归一化流的方法。与 [10] 中的图像级记忆方法相比，PatchCore 仅需 5/1 个正常样本即可达到相当的定位与检测性能。

### 4.6 其他基准上的评估

**表 6：mSTC [52, 32] 上的异常分割与 MTD [26] 上的异常检测结果**（对比 [42] 中报告的结果）。

| mSTC | CAVGA-Ru [52] | SPADE [10] | PaDiM [14] | $\text{PatchCore-10\%}$ |
| --- | :---: | :---: | :---: | :---: |
| 像素级 AUROC [%] | 85 | 89.9 | 91.2 | **91.8** |

| MTD | GANomaly [2] | 1-NN [35] | DifferNet [42] | $\text{PatchCore-10\%}$ |
| --- | :---: | :---: | :---: | :---: |
| AUROC [%] | 76.6 | 80.0 | 97.7 | **97.9** |

我们在另外两个基准上评估了 PatchCore：**ShanghaiTech Campus (STC)** [32] 与 **Magnetic Tile Defects (MTD)** [26]。在 STC 下采样视频集 mSTC 上（图像缩放至 $256 \times 256$ [14]），由于场景更接近 ImageNet 自然图像，我们采用第 3、4 层深层特征，其余超参数不做调优。表 6（上）的 SOTA 异常定位结果表明 PatchCore 具有良好的跨领域迁移能力。在 MTD 数据集上，磁瓦缺陷图像尺寸不一，PaDiM 等空间刚性方法无法直接应用，且正常数据本身具有类似异常的高变异性 [42]。遵循 [42] 协议评估，PatchCore 取得了持平甚至略优于 DifferNet 的性能（表 6 下）。

---

## 5. 结论

本文提出了面向冷启动异常检测的 **PatchCore** 算法，仅利用正常样本即可在测试时检测并分割异常数据。通过结合从 ImageNet 预训练网络提取的局部感知正常补丁级特征记忆库与核心集下采样，PatchCore 在最大化测试时正常上下文与最小化运行时间之间取得了出色平衡，以极低计算开销在工业异常检测基准上实现了 SOTA 级检测与定位性能（在 MVTec 上图像级 AUROC 超过 99%，并在小样本场景下展现最高样本效率）。

* **更广泛的影响**：自动工业异常检测是计算机视觉最成功的应用之一，PatchCore 的改进对该领域从业者具有重要价值。本工作专注于工业异常检测，负面社会影响有限。
* **局限性**：尽管 PatchCore 无需针对目标领域专门适配即可高效完成工业异常检测，但其适用性受限于所依赖预训练特征的可迁移性。将 PatchCore 的优势与特征域适配相结合是未来值得探索的方向。

---

## 致谢

感谢 Yasser Jadidi 和 Alex Smola 对计算基础设施搭建的支持。K.R. 感谢国际马克斯·普朗克智能系统研究学院（IMPRS-IS）以及欧洲学习与智能系统实验室（ELLIS）博士项目的资助。

---

## 补充材料（Supplementary）

### 附录 A：实现细节

模型使用 Python 3.7 [51] 和 PyTorch [37] 实现，实验在 Nvidia Tesla V4 GPU 上运行。预训练模型取自 `torchvision` 和 PyTorch Image Models（`timm`）[53]。为便于公平对比，默认沿用 [10, 14] 采用 **WideResNet50** [57] 主干网络，补丁级特征取自第 2、3 残差块最终输出的特征图聚合。所有最近邻检索与距离计算均使用 `faiss` [27]。

### 附录 B：MVTec AD 完整对比

本节提供 MVTec AD 上更细致的模型与全类别对比（对应正文 §4.2，结果见表 S1、表 S2 和表 S3）。$\text{PatchCore-25\%}$ 完美解决了 15 个 MVTec 子数据集中的 6 个，并在大多数类别及平均指标上取得最高 AUROC。图 S3 展示了 PatchCore 变体及 WideResNet50 复现的 SPADE、PaDiM 的 PR 曲线与 ROC 曲线，以及 100% 召回和 F1 最优阈值下的分类错误——PatchCore 在明确工作点下始终保持极低分类错误。表 S4 展示了 $\text{PatchCore-1\%}$ 在更大分辨率（$280 \times 280$）与 WideResNet-101 主干网络下的全类别细粒度结果。

### 附录 C：补充消融实验与细节

#### C.1 详细少样本实验结果

表 S5 给出了正文 §4.5 少样本实验的详细数值，PatchCore 在检测与异常定位指标上均持续领先。

#### C.2 对预训练主干网络的依赖性

表 S6 测试了 PatchCore 在不同主干网络下的表现，结果显示整体性能在不同主干间高度稳定。选用 WideResNet50 是为了与 SPADE 和 PaDiM 保持可比性。

#### C.3 图像分辨率的影响

正文为与先前工作对比采用 $224 \times 224$ 分辨率。图 S4 将图像尺寸扩展至 $288 \times 288$、$360 \times 360$、$448 \times 448$，并将邻域大小 $P$ 设为 3、5、7、9。观察到检测性能略有提升并趋于饱和，而异常分割性能持续提升——若应用高度重视定位精度，提高输入分辨率是值得验证的有效手段。

#### C.4 残余误分类分析

![图 S1：残余假阳性（False Positive）分类可视化](images/paper_fig_10.png)

*图 S1：F1 最优阈值下残余假阳性分类可视化。不同颜色表示误差来源：橙色为被误判为异常的高度正常样本变异；蓝色为标注边界模糊（本身也可标为异常的变化）；橄榄绿为被误判为异常的背景变化。*

![图 S2：残余假阴性（False Negative）分类可视化](images/paper_fig_11.png)

*图 S2：F1 最优阈值下残余假阴性分类可视化。不同颜色表示误差来源：橙色为高度正常变异导致的混淆；绿色为已成功定位异常但赋予的异常权重不足；粉色为未能检出的异常；紫色为因中心裁剪预处理丢失的异常（共 1 例）；灰色为在更高图像分辨率下可检出的细粒度异常。*

极高的图像级检测精度使我们得以逐一审视全部残余误分类。在 F1 最优阈值下，共剩余 **19 例假阳性**和 **23 例假阴性**（全部可视化于图 S1 和图 S2）。分析表明：
- **假阳性**（图 S1）主要源于（a）标注歧义（蓝色，图像变化本身也可标为异常）以及（b）极高的正常类内变异（橙色，酷似异常）。前者难以仅靠算法解决，后者则可通过与轻量级正常域适配相结合来改善。
- **假阴性**（图 S2）中，很大一部分异常其实已被良好定位，只是异常区域权重略低（绿色），有望通过后处理解决；其余主要源于高正常变异混淆以及细粒度缺陷（提高分辨率可检出）；完全漏检的异常极少，其中 1 例是因中心裁剪预处理直接裁掉了异常区域（紫色）。

#### C.5 局部感知、下采样与全类别详细数据表

见下文表 S1–S6 及图 S3–S6。

Table S1: Anomaly Detection Performance (AUROC) on MVTec AD [[5]]. PaDiM∗ denotes a result from [[14]] with a backbone specifically selected for the task of image-level anomaly detection, which we could not reproduce.

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ↓方法 \ 数据集→ | Avg | Bottle | Cable | Capsule | Carpet | Grid | Hazeln. | Leather | Metal Nut | Pill | Screw | Tile | Toothb. | Trans. | Wood | Zipper |
| GeoTrans [[20]] | 67.2 | 74.4 | 78.3 | 67.0 | 43.7 | 61.9 | 35.9 | 84.1 | 81.3 | 63.0 | 50.0 | 41.7 | 97.2 | 86.9 | 61.1 | 82.0 |
| GANomaly [[2]] | 76.2 | 89.2 | 75.7 | 73.2 | 69.9 | 70.8 | 78.5 | 84.2 | 70.0 | 74.3 | 74.6 | 79.4 | 65.3 | 79.2 | 83.4 | 74.5 |
| DSEBM [[58]] | 70.9 | 81.8 | 68.5 | 59.4 | 41.3 | 71.7 | 76.2 | 41.6 | 67.9 | 80.6 | 99.9 | 69.0 | 78.1 | 74.1 | 95.2 | 58.4 |
| OCSVM [[3]] | 71.9 | 99.0 | 80.3 | 54.4 | 62.7 | 41.0 | 91.1 | 88.0 | 61.1 | 72.9 | 74.7 | 87.6 | 61.9 | 56.7 | 95.3 | 51.7 |
| ITAE [[25]] | 83.9 | 94.1 | 83.2 | 68.1 | 70.6 | 88.3 | 85.5 | 86.2 | 66.7 | 78.6 | 100 | 73.5 | 100 | 84.3 | 92.3 | 87.6 |
| SPADE [[10]] | 85.5 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| CAVGA-Rw [[52]] | 90 | 96 | 92 | 93 | 88 | 84 | 97 | 89 | 82 | 86 | 81 | 97 | 89 | 99 | 79 | 96 |
| PatchSVDD [[56]] | 92.1 | 98.6 | 90.3 | 76.7 | 92.9 | 94.6 | 92.0 | 90.9 | 94.0 | 86.1 | 81.3 | 97.8 | 100 | 91.5 | 96.5 | 97.9 |
| DifferNet [[42]] | 94.9 | 99.0 | 95.9 | 86.9 | 92.9 | 84.0 | 99.3 | 97.1 | 96.1 | 88.8 | 96.3 | 99.4 | 98.6 | 91.1 | 99.8 | 95.1 |
| PaDiM [[14]] | 95.3 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| MahalanobisAD [[40]] | 95.8 | 100 | 95.0 | 95.1 | 100 | 89.7 | 99.1 | 100 | 94.7 | 88.7 | 85.2 | 99.8 | 96.9 | 95.5 | 99.6 | 97.9 |
| PaDiM∗ [[14]] | 97.9 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| PatchCore-25%% | 99.1 | 100 | 99.5 | 98.1 | 98.7 | 98.2 | 100 | 100 | 100 | 96.6 | 98.1 | 98.7 | 100 | 100 | 99.2 | 99.4 |
| PatchCore-10%% | 99.0 | 100 | 99.4 | 97.8 | 98.7 | 97.9 | 100 | 100 | 100 | 96.0 | 97.0 | 98.9 | 99.7 | 100 | 99.0 | 99.5 |
| PatchCore-1% | 99.0 | 100 | 99.3 | 98.0 | 98.0 | 98.6 | 100 | 100 | 99.7 | 97.0 | 96.4 | 99.4 | 100 | 99.9 | 99.2 | 99.2 |

Table S2: Anomaly Segmentation Performance on MVTec [[5]], as measured in pixelwise AUROC.

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ↓方法 \ 数据集→ | Avg | Bottle | Cable | Capsule | Carpet | Grid | Hazeln. | Leather | Metal Nut | Pill | Screw | Tile | Toothb. | Trans. | Wood | Zipper |
| vis. expl. VAE [[31]] | 86 | 87 | 90 | 74 | 78 | 73 | 98 | 95 | 94 | 83 | 97 | 80 | 94 | 93 | 77 | 78 |
| AESSIM [[5]] | 87 | 93 | 82 | 94 | 87 | 94 | 97 | 78 | 89 | 91 | 96 | 59 | 92 | 90 | 73 | 88 |
| γγ-VAE + grad. [[15]] | 88.8 | 93.1 | 88.0 | 91.7 | 72.7 | 97.9 | 98.8 | 89.7 | 91.4 | 93.5 | 97.2 | 58.1 | 98.3 | 93.1 | 80.9 | 87.1 |
| CAVGA-Rw [[52]] | 89 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| PatchSVDD [[56]] | 95.7 | 98.1 | 96.8 | 95.8 | 92.6 | 96.2 | 97.5 | 97.4 | 98.0 | 95.1 | 95.7 | 91.4 | 98.1 | 97.0 | 90.8 | 95.1 |
| SPADE [[10]] | 96.0 | 98.4 | 97.2 | 99.0 | 97.5 | 93.7 | 99.1 | 97.6 | 98.1 | 96.5 | 98.9 | 87.4 | 97.9 | 94.1 | 88.5 | 96.5 |
| PaDiM [[14]] | 97.5 | 98.3 | 96.7 | 98.5 | 99.1 | 97.3 | 98.2 | 99.2 | 97.2 | 95.7 | 98.5 | 94.1 | 98.8 | 98.5 | 94.9 | 98.5 |
| PatchCore-25%% | 98.1 | 98.6 | 98.4 | 98.8 | 99.0 | 98.7 | 98.7 | 99.3 | 98.4 | 97.4 | 99.4 | 95.6 | 98.7 | 96.3 | 95.0 | 98.8 |
| PatchCore-10%% | 98.1 | 98.6 | 98.5 | 98.9 | 99.1 | 98.7 | 98.7 | 99.3 | 98.4 | 97.6 | 99.4 | 95.9 | 98.7 | 96.4 | 95.1 | 98.9 |
| PatchCore-1% | 98.0 | 98.5 | 98.2 | 98.8 | 98.9 | 98.6 | 98.6 | 99.3 | 98.4 | 97.1 | 99.2 | 96.1 | 98.5 | 94.9 | 95.1 | 98.8 |

Table S3: Anomaly Segmentation Performance on MVTec [[5]], as measured in PRO [%%] [[5], [10]].

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ↓方法 \ 数据集→ | Avg | Bottle | Cable | Capsule | Carpet | Grid | Hazeln. | Leather | Metal Nut | Pill | Screw | Tile | Toothb. | Trans. | Wood | Zipper |
| AESSIM [[5]] | 69.4 | 83.4 | 47.8 | 86.0 | 64.7 | 84.9 | 91.6 | 56.1 | 60.3 | 83.0 | 88.7 | 17.5 | 78.4 | 72.5 | 60.5 | 66.5 |
| Student [[6]] | 85.7 | 91.8 | 86.5 | 91.6 | 69.5 | 81.9 | 93.7 | 81.9 | 89.5 | 93.5 | 92.8 | 91.2 | 86.3 | 70.1 | 72.5 | 93.3 |
| SPADE [[10]] | 91.7 | 95.5 | 90.9 | 93.7 | 94.7 | 86.7 | 95.4 | 97.2 | 94.4 | 94.6 | 96.0 | 75.6 | 93.5 | 87.4 | 87.4 | 92.6 |
| PaDiM [[14]] | 92.1 | 94.8 | 88.8 | 93.5 | 96.2 | 94.6 | 92.6 | 97.8 | 85.6 | 92.7 | 94.4 | 86.0 | 93.1 | 84.5 | 91.1 | 95.9 |
| PatchCore-25%% | 93.4 | 96.2 | 92.5 | 95.5 | 96.6 | 96.0 | 93.8 | 98.9 | 91.4 | 93.2 | 97.9 | 87.3 | 91.5 | 83.7 | 89.4 | 97.1 |
| PatchCore-10%% | 93.5 | 96.1 | 92.6 | 95.5 | 96.6 | 95.9 | 93.9 | 98.9 | 91.3 | 94.1 | 97.9 | 87.4 | 91.4 | 83.5 | 89.6 | 97.1 |
| PatchCore-1% | 93.1 | 95.9 | 91.6 | 95.5 | 96.5 | 96.1 | 93.8 | 98.9 | 91.2 | 92.9 | 97.1 | 88.3 | 90.2 | 81.2 | 89.5 | 97.0 |

Table S4: Anomaly Detection and Localization Performance (AUROC) on MVTec AD [[5]] with PatchCore-1% using larger images (OPEN280×280)280\times 280) and a WideResNet101 backbone.

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ↓指标 \ 数据集→ | Avg | Bottle | Cable | Capsule | Carpet | Grid | Hazeln. | Leather | Metal Nut | Pill | Screw | Tile | Toothb. | Trans. | Wood | Zipper |
| PatchCore-1%, Hierarchies (2, 3), Imagesize 280 | | | | | | | | | | | | | | | |  |
| AUROC | 99.4 | 100 | 99.6 | 98.2 | 98.4 | 99.8 | 100 | 100 | 100 | 97.2 | 98.9 | 98.9 | 100 | 100 | 99.5 | 99.9 |
| pwAUROC | 98.2 | 98.6 | 98.4 | 99.1 | 98.7 | 98.7 | 98.8 | 99.3 | 98.8 | 97.8 | 99.3 | 96.1 | 98.8 | 96.4 | 95.1 | 98.9 |
| PRO | 94.4 | 96.6 | 93.8 | 96.0 | 97.4 | 96.8 | 91.2 | 99.1 | 94.8 | 94.0 | 97.5 | 89.5 | 95.5 | 84.8 | 91.7 | 97.8 |
| PatchCore-1%, Hierarchies (1, 2, 3), Imagesize 280 | | | | | | | | | | | | | | | |  |
| AUROC | 99.2 | 100 | 99.7 | 98.1 | 98.2 | 98.3 | 100 | 100 | 100 | 97.1 | 99.0 | 98.9 | 98.9 | 99.7 | 99.9 | 99.7 |
| pwAUROC | 98.4 | 98.6 | 98.7 | 99.1 | 98.7 | 98.8 | 98.8 | 99.3 | 99.0 | 98.6 | 99.5 | 96.3 | 98.9 | 97.1 | 95.2 | 99.0 |
| PRO | 95.0 | 96.6 | 94.6 | 96.3 | 97.5 | 97.0 | 91.5 | 99.1 | 95.4 | 96.0 | 98.1 | 90.0 | 95.8 | 85.9 | 92.0 | 98.0 |

![](images/paper_fig_12.png)

![](images/paper_fig_13.png)

![](images/paper_fig_14.png)

![](images/paper_fig_15.png)

Figure S3: Precision-Recall curves (left) and ROC curves (right) for PatchCore , variants and comparable methods SPADE [[10]] and PaDiM [[14]]. Different colors in the lines correspond to difference MVTec classes.

Table S5: Low-Shot Anomaly Detection Performance on MVTec [[5]], as measured on AUROC.

|  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ↓方法 \ 样本数→ | 1 | 2 | 5 | 10 | 16 | 20 | 50 |
| 保留样本比例 (%)% | 0.4 | 0.8 | 2.1 | 4.1 | 6.6 | 8.3 | 21 |
| **图像级 AUROC** | | | | | | | |
| SPADE | 71.6 ±± 0.7 | 73.4 ±± 1.3 | 75.2 ±± 1.5 | 77.5 ±± 1.1 | 78.9 ±± 0.9 | 79.6 ±± 0.8 | 81.1 ±± 0.4 |
| PaDiM | 76.1 ±± 0.4 | 78.9 ±± 0.6 | 81.0 ±± 0.2 | 83.2 ±± 0.7 | 85.5 ±± 0.6 | 86.5 ±± 0.3 | 90.1 ±± 0.3 |
| DifferNet | - | - | - | - | 87.3 | - | - |
| PatchCore-10% | 83.4 ±± 0.6 | 86.4 ±± 0.9 | 90.8 ±± 0.8 | 93.6 ±± 0.6 | 95.4 ±± 0.7 | 95.8 ±± 0.6 | 97.5 ±± 0.3 |
| PatchCore-25% | 84.1 ±± 0.7 | 87.2 ±± 1.0 | 91.0 ±± 0.9 | 93.8 ±± 0.5 | 95.5 ±± 0.6 | 95.9 ±± 0.6 | 97.7 ±± 0.4 |
| **像素级 AUROC** | | | | | | | |
| SPADE | 91.9 ±± 0.3 | 93.1 ±± 0.2 | 94.5 ±± 0.1 | 95.4 ±± 0.1 | 95.7 ±± 0.2 | 95.7 ±± 0.2 | 96.2 ±± 0.0 |
| PaDiM | 88.2 ±± 0.3 | 90.5 ±± 0.2 | 92.5 ±± 0.1 | 93.9 ±± 0.1 | 94.8 ±± 0.1 | 95.1 ±± 0.1 | 96.3 ±± 0.0 |
| PatchCore-10% | 92.0 ±± 0.2 | 93.1 ±± 0.2 | 94.8 ±± 0.1 | 96.2 ±± 0.1 | 96.8 ±± 0.3 | 96.9 ±± 0.3 | 97.8 ±± 0.0 |
| PatchCore-25% | 92.4 ±± 0.3 | 93.3 ±± 0.2 | 94.8 ±± 0.1 | 96.1 ±± 0.1 | 96.8 ±± 0.3 | 96.9 ±± 0.3 | 97.7 ±± 0.0 |
| **PRO 指标** | | | | | | | |
| SPADE | 83.5 ±± 0.4 | 85.8 ±± 0.1 | 88.3 ±± 0.2 | 89.6 ±± 0.1 | 90.1 ±± 0.2 | 90.1 ±± 0.3 | 90.8 ±± 0.1 |
| PaDiM | 72.4 ±± 1.2 | 77.8 ±± 0.7 | 82.7 ±± 0.2 | 85.9 ±± 0.2 | 87.5 ±± 0.2 | 88.2 ±± 0.2 | 90.4 ±± 0.1 |
| PatchCore-10% | 82.4 ±± 0.3 | 85.1 ±± 0.3 | 88.7 ±± 0.2 | 90.9 ±± 0.1 | 91.8 ±± 0.2 | 92.0 ±± 0.2 | 93.0 ±± 0.1 |
| PatchCore-25% | 83.7 ±± 0.5 | 86.0 ±± 0.3 | 88.8 ±± 0.2 | 90.9 ±± 0.1 | 91.7 ±± 0.1 | 91.9 ±± 0.2 | 92.8 ±± 0.0 |

Table S6: Anomaly Detection Performance on MVTec [[5]], as measured on AUROC.

| ↓主干网络 | %M 保留比例 (%) | Img. AUROC | Pw. AUROC | PRO |
| --- | --- | --- | --- | --- |
| ResNet50 [[23]] | 10 | 99.0 | 98.1 | 93.3 |
|  | 1 | 98.7 | 97.8 | 93.3 |
| WideResNet50 [[57]] | 10 | 98.9 | 98.1 | 93.5 |
|  | 1 | 99.0 | 98.0 | 93.1 |
| ResNet101 [[23]] | 10 | 98.6 | 97.9 | 92.5 |
|  | 1 | 98.7 | 97.8 | 92.2 |
| WideResNet101 [[57]] | 10 | 99.1 | 98.2 | 93.4 |
|  | 1 | 99.0 | 98.1 | 93.0 |
| ResNeXt101 [[55]] | 10 | 98.9 | 98.0 | 92.8 |
|  | 1 | 98.7 | 97.8 | 92.6 |

![](images/paper_fig_16.png)

Figure S4: Influence of image size (S) and neighbourhood size (P) on PatchCore performance. The PatchCore baseline with default values is included for reference.

![](images/paper_fig_17.png)

*图 S5：局部感知与网络特征深度对异常检测性能（含 PRO 指标）的影响。*

![](images/paper_fig_18.png)

*图 S6：不同下采样方法在各项指标（含 PRO）上的性能保持对比。*

For completeness we repeat the Figures 4 and 5 from the main paper with included PRO score results in
[S5](#A3.F5 "Figure S5 ‣ C.5 Local Awareness and Subsampling ‣ Appendix C Additional Ablations & Details ‣ Towards Total Recall in Industrial Anomaly Detection") and [S6](#A3.F6 "Figure S6 ‣ C.5 Local Awareness and Subsampling ‣ Appendix C Additional Ablations & Details ‣ Towards Total Recall in Industrial Anomaly Detection").


---

## 参考文献（References）

* [1]

  Pankaj Agarwal, Sariel Har, Peled Kasturi, and R Varadarajan.
  Geometric approximation via coresets.
  Combinatorial and Computational Geometry, 52, 11 2004.
* [2]

  Samet Akcay, Amir Atapour-Abarghouei, and Toby P Breckon.
  Ganomaly: Semi-supervised anomaly detection via adversarial training.
  In Asian Conference on Computer Vision, pages 622–637.
  Springer, 2018.
* [3]

  Jerone Andrews, Thomas Tanay, Edward Morton, and Lewis Griffin.
  Transfer representation-learning for anomaly detection.
  07 2016.
* [4]

  Liron Bergman, Niv Cohen, and Yedid Hoshen.
  Deep nearest neighbor anomaly detection.
  CoRR, abs/2002.10445, 2020.
* [5]

  Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger.
  Mvtec ad – a comprehensive real-world dataset for unsupervised
  anomaly detection.
  In Proceedings of the IEEE/CVF Conference on Computer Vision and
  Pattern Recognition (CVPR), June 2019.
* [6]

  Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger.
  Uninformed students: Student-teacher anomaly detection with
  discriminative latent embeddings.
  In Proceedings of the IEEE/CVF Conference on Computer Vision and
  Pattern Recognition (CVPR), June 2020.
* [7]

  Paul Bergmann, Sindy Löwe, Michael Fauser, David Sattlegger, and Carsten
  Steger.
  Improving unsupervised defect segmentation by applying structural
  similarity to autoencoders.
  Proceedings of the 14th International Joint Conference on
  Computer Vision, Imaging and Computer Graphics Theory and Applications,
  2019.
* [8]

  Wieland Brendel and Matthias Bethge.
  Approximating CNNs with bag-of-local-features models works
  surprisingly well on imagenet.
  In International Conference on Learning Representations, 2019.
* [9]

  Kenneth L. Clarkson.
  Coresets, sparse greedy approximation, and the frank-wolfe algorithm.
  ACM Trans. Algorithms, 6(4), Sept. 2010.
* [10]

  Niv Cohen and Yedid Hoshen.
  Sub-image anomaly detection with deep pyramid correspondences.
  CoRR, abs/2005.02357, 2020.
* [11]

  Sanjoy Dasgupta and Anupam Gupta.
  An elementary proof of a theorem of johnson and lindenstrauss.
  Random Structures & Algorithms, 22(1):60–65, 2003.
* [12]

  Diana Davletshina, Valentyn Melnychuk, Viet Tran, Hitansh Singla, Max
  Berrendorf, Evgeniy Faerman, Michael Fromm, and Matthias Schubert.
  Unsupervised anomaly detection for x-ray images, 2020.
* [13]

  Lucas Deecke, Robert Vandermeulen, Lukas Ruff, Stephan Mandt, and Marius Kloft.
  Image anomaly detection with generative adversarial networks.
  In Michele Berlingerio, Francesco Bonchi, Thomas Gärtner, Neil
  Hurley, and Georgiana Ifrim, editors, Machine Learning and Knowledge
  Discovery in Databases, pages 3–17, Cham, 2019. Springer International
  Publishing.
* [14]

  Thomas Defard, Aleksandr Setkov, Angelique Loesch, and Romaric Audigier.
  Padim: A patch distribution modeling framework for anomaly detection
  and localization.
  In Alberto Del Bimbo, Rita Cucchiara, Stan Sclaroff, Giovanni Maria
  Farinella, Tao Mei, Marco Bertini, Hugo Jair Escalante, and Roberto Vezzani,
  editors, Pattern Recognition. ICPR International Workshops and
  Challenges, pages 475–489, Cham, 2021. Springer International Publishing.
* [15]

  David Dehaene, Oriel Frigo, Sébastien Combrexelle, and Pierre Eline.
  Iterative energy-based projection on a normal data manifold for
  anomaly localization.
  In International Conference on Learning Representations, 2020.
* [16]

  J. Deng, W. Dong, R. Socher, L. Li, Kai Li, and Li Fei-Fei.
  Imagenet: A large-scale hierarchical image database.
  In 2009 IEEE Conference on Computer Vision and Pattern
  Recognition, pages 248–255, 2009.
* [17]

  Laurent Dinh, Jascha Sohl-Dickstein, and Samy Bengio.
  Density estimation using real NVP.
  In 5th International Conference on Learning Representations,
  ICLR 2017, Toulon, France, April 24-26, 2017, Conference Track
  Proceedings. OpenReview.net, 2017.
* [18]

  Eleazar Eskin, Andrew Arnold, Michael Prerau, Leonid Portnoy, and Sal Stolfo.
  A Geometric Framework for Unsupervised Anomaly Detection, pages
  77–101.
  Springer US, Boston, MA, 2002.
* [19]

  Dan Feldman, Matthew Faulkner, and Andreas Krause.
  Scalable training of mixture models via coresets.
  In J. Shawe-Taylor, R. Zemel, P. Bartlett, F. Pereira, and K. Q.
  Weinberger, editors, Advances in Neural Information Processing Systems,
  volume 24, pages 2142–2150. Curran Associates, Inc., 2011.
* [20]

  Izhak Golan and Ran El-Yaniv.
  Deep anomaly detection using geometric transformations.
  In S. Bengio, H. Wallach, H. Larochelle, K. Grauman, N. Cesa-Bianchi,
  and R. Garnett, editors, Advances in Neural Information Processing
  Systems, volume 31, pages 9758–9769. Curran Associates, Inc., 2018.
* [21]

  Dong Gong, Lingqiao Liu, Vuong Le, Budhaditya Saha, Moussa Reda Mansour, Svetha
  Venkatesh, and Anton van den Hengel.
  Memorizing normality to detect anomaly: Memory-augmented deep
  autoencoder for unsupervised anomaly detection.
  In Proceedings of the IEEE/CVF International Conference on
  Computer Vision (ICCV), October 2019.
* [22]

  Sariel Har-Peled and Akash Kushal.
  Smaller coresets for k-median and k-means clustering.
  Discrete and Computational Geometry, 37:3–19, 12 2007.
* [23]

  Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun.
  Deep residual learning for image recognition.
  In Proceedings of the IEEE Conference on Computer Vision and
  Pattern Recognition (CVPR), June 2016.
* [24]

  Geoffrey Hinton, Oriol Vinyals, and Jeffrey Dean.
  Distilling the knowledge in a neural network.
  In NIPS Deep Learning and Representation Learning Workshop,
  2015.
* [25]

  Chaoqing Huang, Jinkun Cao, Fei Ye, Maosen Li, Ya Zhang, and Cewu Lu.
  Inverse-transform autoencoder for anomaly detection.
  CoRR, abs/1911.10676, 2019.
* [26]

  Yibin Huang, C. Qiu, and K. Yuan.
  Surface defect saliency of magnetic tile.
  The Visual Computer, 36:85–96, 2018.
* [27]

  Jeff Johnson, Matthijs Douze, and Hervé Jégou.
  Billion-scale similarity search with gpus.
  IEEE Transactions on Big Data, pages 1–1, 2019.
* [28]

  Andrei Kapishnikov, Tolga Bolukbasi, Fernanda Viegas, and Michael Terry.
  Xrai: Better attributions through regions.
  In Proceedings of the IEEE/CVF International Conference on
  Computer Vision (ICCV), October 2019.
* [29]

  Ki Hyun Kim, Sangwoo Shim, Yongsub Lim, Jongseob Jeon, Jeongwoo Choi, Byungchan
  Kim, and Andre S. Yoon.
  Rapp: Novelty detection with reconstruction along projection pathway.
  In International Conference on Learning Representations, 2020.
* [30]

  Durk P Kingma and Prafulla Dhariwal.
  Glow: Generative flow with invertible 1x1 convolutions.
  In S. Bengio, H. Wallach, H. Larochelle, K. Grauman, N. Cesa-Bianchi,
  and R. Garnett, editors, Advances in Neural Information Processing
  Systems, volume 31. Curran Associates, Inc., 2018.
* [31]

  Wenqian Liu, Runze Li, Meng Zheng, Srikrishna Karanam, Ziyan Wu, Bir Bhanu,
  Richard J. Radke, and Octavia Camps.
  Towards visually explaining variational autoencoders.
  In Proceedings of the IEEE/CVF Conference on Computer Vision and
  Pattern Recognition (CVPR), June 2020.
* [32]

  W. Liu, D. Lian W. Luo, and S. Gao.
  Future frame prediction for anomaly detection – a new baseline.
  In 2018 IEEE Conference on Computer Vision and Pattern
  Recognition (CVPR), 2018.
* [33]

  Prasanta Chandra Mahalanobis.
  On the generalized distance in statistics.
  Proceedings of the National Institute of Sciences (Calcutta),
  2:49–55, 1936.
* [34]

  Ben Mussay, Margarita Osadchy, Vladimir Braverman, Samson Zhou, and Dan
  Feldman.
  Data-independent neural pruning via coresets.
  In International Conference on Learning Representations, 2020.
* [35]

  Tiago S. Nazaré, Rodrigo Fernandes de Mello, and Moacir A. Ponti.
  Are pre-trained cnns good feature extractors for anomaly detection in
  surveillance videos?
  CoRR, abs/1811.08495, 2018.
* [36]

  Duc Tam Nguyen, Zhongyu Lou, Michael Klar, and Thomas Brox.
  Anomaly detection with multiple-hypotheses predictions.
  In Kamalika Chaudhuri and Ruslan Salakhutdinov, editors, Proceedings of the 36th International Conference on Machine Learning,
  volume 97 of Proceedings of Machine Learning Research, pages
  4800–4809. PMLR, 09–15 Jun 2019.
* [37]

  Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory
  Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban
  Desmaison, Andreas Köpf, Edward Yang, Zach DeVito, Martin Raison, Alykhan
  Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, Junjie Bai, and Soumith
  Chintala.
  Pytorch: An imperative style, high-performance deep learning library,
  2019.
* [38]

  Pramuditha Perera, Ramesh Nallapati, and Bing Xiang.
  Ocgan: One-class novelty detection using gans with constrained latent
  representations.
  In Proceedings of the IEEE/CVF Conference on Computer Vision and
  Pattern Recognition (CVPR), June 2019.
* [39]

  Stanislav Pidhorskyi, Ranya Almohsen, Donald A. Adjeroh, and Gianfranco
  Doretto.
  Generative probabilistic novelty detection with adversarial
  autoencoders.
  In Proceedings of the 32nd International Conference on Neural
  Information Processing Systems, NIPS’18, page 6823–6834, Red Hook, NY,
  USA, 2018. Curran Associates Inc.
* [40]

  Oliver Rippel, Patrick Mertens, and Dorit Merhof.
  Modeling the distribution of normal data in pre-trained deep features
  for anomaly detection.
  In 2020 25th International Conference on Pattern Recognition
  (ICPR), pages 6726–6733, 2021.
* [41]

  Karsten Roth, Timo Milbich, Samarth Sinha, Prateek Gupta, Bjorn Ommer, and
  Joseph Paul Cohen.
  Revisiting training strategies and generalization performance in deep
  metric learning.
  In Hal Daumé III and Aarti Singh, editors, Proceedings of the
  37th International Conference on Machine Learning, volume 119 of Proceedings of Machine Learning Research, pages 8242–8252. PMLR, 13–18 Jul
  2020.
* [42]

  Marco Rudolph, Bastian Wandt, and Bodo Rosenhahn.
  Same same but differnet: Semi-supervised defect detection with
  normalizing flows.
  In Winter Conference on Applications of Computer Vision (WACV),
  Jan. 2021.
* [43]

  Mohammad Sabokrou, Mohammad Khalooei, Mahmood Fathy, and Ehsan Adeli.
  Adversarially learned one-class classifier for novelty detection.
  In Proceedings of the IEEE Conference on Computer Vision and
  Pattern Recognition (CVPR), June 2018.
* [44]

  Mayu Sakurada and Takehisa Yairi.
  Anomaly detection using autoencoders with nonlinear dimensionality
  reduction.
  In Proceedings of the MLSDA 2014 2nd Workshop on Machine
  Learning for Sensory Data Analysis, MLSDA’14, page 4–11, New York, NY,
  USA, 2014. Association for Computing Machinery.
* [45]

  Mohammadreza Salehi, Niousha Sadjadi, Soroosh Baselizadeh, Mohammad Hossein
  Rohban, and Hamid R. Rabiee.
  Multiresolution knowledge distillation for anomaly detection, 2020.
* [46]

  Bernhard Schölkopf, Robert C. Williamson, Alex J. Smola, John Shawe-Taylor,
  and John C. Platt.
  Support vector method for novelty detection.
  In Advances in Neural Information Processing Systems 12, pages
  582–588, Cambridge, MA, USA, June 2000. Max-Planck-Gesellschaft, MIT Press.
* [47]

  R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D.
  Batra.
  Grad-cam: Visual explanations from deep networks via gradient-based
  localization.
  In 2017 IEEE International Conference on Computer Vision
  (ICCV), pages 618–626, 2017.
* [48]

  Ozan Sener and Silvio Savarese.
  Active learning for convolutional neural networks: A core-set
  approach.
  In International Conference on Learning Representations, 2018.
* [49]

  Samarth Sinha, Han Zhang, Anirudh Goyal, Yoshua Bengio, Hugo Larochelle, and
  Augustus Odena.
  Small-GAN: Speeding up GAN training using core-sets.
  In Hal Daumé III and Aarti Singh, editors, Proceedings of the
  37th International Conference on Machine Learning, volume 119 of Proceedings of Machine Learning Research, pages 9005–9015. PMLR, 13–18 Jul
  2020.
* [50]

  David M. J. Tax and Robert P. W. Duin.
  Support vector data description.
  Machine Learning, 54:45–66, 2004.
* [51]

  Guido Van Rossum and Fred L. Drake.
  Python 3 Reference Manual.
  CreateSpace, Scotts Valley, CA, 2009.
* [52]

  Shashanka Venkataramanan, Kuan-Chuan Peng, Rajat Vikram Singh, and Abhijit
  Mahalanobis.
  Attention guided anomaly localization in images.
  In Andrea Vedaldi, Horst Bischof, Thomas Brox, and Jan-Michael Frahm,
  editors, Computer Vision – ECCV 2020, pages 485–503, Cham, 2020.
  Springer International Publishing.
* [53]

  Ross Wightman.
  Pytorch image models.
  <https://github.com/rwightman/pytorch-image-models>, 2019.
* [54]

  Laurence A. Wolsey and George L. Nemhauser.
  Integer and Combinatorial Optimization.
  Wiley Series in Discrete Mathematics and Optimization. Wiley, 2014.
* [55]

  Saining Xie, Ross Girshick, Piotr Dollar, Zhuowen Tu, and Kaiming He.
  Aggregated residual transformations for deep neural networks.
  In Proceedings of the IEEE Conference on Computer Vision and
  Pattern Recognition (CVPR), July 2017.
* [56]

  Jihun Yi and Sungroh Yoon.
  Patch svdd: Patch-level svdd for anomaly detection and segmentation.
  In Proceedings of the Asian Conference on Computer Vision
  (ACCV), November 2020.
* [57]

  Sergey Zagoruyko and Nikos Komodakis.
  Wide residual networks.
  In Edwin R. Hancock Richard C. Wilson and William A. P. Smith,
  editors, Proceedings of the British Machine Vision Conference (BMVC),
  pages 87.1–87.12. BMVA Press, September 2016.
* [58]

  Shuangfei Zhai, Yu Cheng, Weining Lu, and Zhongfei Zhang.
  Deep structured energy based models for anomaly detection.
  In Maria Florina Balcan and Kilian Q. Weinberger, editors, Proceedings of The 33rd International Conference on Machine Learning,
  volume 48 of Proceedings of Machine Learning Research, pages
  1100–1109, New York, New York, USA, 20–22 Jun 2016. PMLR.
* [59]

  Zhou Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli.
  Image quality assessment: from error visibility to structural
  similarity.
  IEEE Transactions on Image Processing, 13(4):600–612, 2004.
* [60]

  Bo Zong, Qi Song, Martin Renqiang Min, Wei Cheng, Cristian Lumezanu, Daeki Cho,
  and Haifeng Chen.
  Deep autoencoding gaussian mixture model for unsupervised anomaly
  detection.
  In International Conference on Learning Representations, 2018.


