# Transformer 注意力机制与线性序列建模架构综述

## 摘要

Transformer 的核心优势在于通过注意力机制直接建模序列中任意位置之间的关系，但标准 Softmax 注意力的计算量随序列长度平方增长，自回归推理还需要持续保存键值缓存（KV Cache）。随着长上下文和边缘部署需求增加，模型效率问题已经从单纯的浮点运算量，扩展到显存容量、内存带宽、数据搬运和跨设备通信等多个层面。

本文以本目录图解资料为基础，梳理自注意力、交叉注意力和多头注意力的基本形式，比较多查询注意力、分组查询注意力、多头潜在注意力、滑动窗口注意力和 FlashAttention 的优化目标，进一步讨论 Linear Transformer、RetNet、RWKV、Mamba、Mamba-2、GLA、Gated DeltaNet 与 Jamba 等线性序列建模架构。最后从边缘智能部署角度给出选型建议：先识别瓶颈，再组合使用缓存压缩、稀疏注意力、I/O 感知计算和状态空间模型，而不是用单一指标判断架构优劣。

**关键词**：Transformer；注意力机制；KV Cache；线性注意力；状态空间模型；长序列；边缘智能

## 1. 引言

注意力机制解决了传统循环神经网络难以充分并行、长距离信息传递路径过长的问题。其基本思想是让当前表示根据查询与键的相关性，对值向量进行加权聚合。该机制具有三个重要性质：

1. **内容寻址**：信息访问由输入内容决定，而非只依赖固定位置。
2. **并行训练**：训练阶段可以通过矩阵运算同时处理多个位置。
3. **灵活的信息交互**：同一序列内部、不同序列之间以及不同模态之间都可以建立联系。

然而，标准注意力需要构造查询与键的两两关系。序列长度为 $n$ 时，稠密注意力的时间和中间状态规模通常达到 $O(n^2)$。在自回归推理中，为避免重复计算历史信息，还需要保存 KV Cache，缓存随层数、上下文长度、KV 头数和并发量增长。

因此，长序列效率优化可以分为四个不同方向：

- 减少 KV 缓存：MQA、GQA、MLA；
- 减少参与计算的位置：滑动窗口等稀疏注意力；
- 减少显存数据搬运：FlashAttention；
- 改变序列建模形式：线性注意力、状态空间模型和混合架构。

这些方向解决的问题不同，不能直接相互替代，也可以在同一系统中组合。

![8 种注意力机制](assets/transformer/attention-mechanisms-overview.png)

## 2. 标准注意力机制

### 2.1 自注意力

自注意力中，查询、键和值都来自同一序列。对输入表示 $X$，通过线性投影得到：

$$Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V$$

缩放点积注意力为：

$$\operatorname{Attention}(Q,K,V)=
\operatorname{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中，$d_k$ 是键向量维度，缩放因子 $\sqrt{d_k}$ 用于避免点积过大导致 Softmax 饱和。

自注意力主要有两种可见范围：

- **双向注意力**：允许关注所有位置，适用于编码器和语言理解任务。
- **因果注意力**：通过掩码禁止关注未来位置，适用于自回归生成。

双向与因果形式改变的是注意力掩码，基本计算式相同。

![自注意力](assets/transformer/self-attention.png)

### 2.2 交叉注意力

交叉注意力的查询来自目标序列，键和值来自源序列：

$$Q=Y W_Q,\qquad K=XW_K,\qquad V=XW_V$$

编码器—解码器翻译模型中，解码器通过交叉注意力读取源语言表示；多模态模型也可以通过同一机制，让文本查询读取图像或其他模态的特征。

其计算开销与源序列长度 $n_s$ 和目标序列长度 $n_t$ 的乘积相关，稠密形式为 $O(n_sn_t)$。

![交叉注意力](assets/transformer/cross-attention.png)

### 2.3 多头注意力

单个注意力头只能在一组投影子空间中衡量相关性。多头注意力（Multi-Head Attention，MHA）使用多组独立投影并行计算：

$$\operatorname{head}_i=\operatorname{Attention}(Q_i,K_i,V_i)$$

$$\operatorname{MHA}(Q,K,V)=
\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)W^O$$

不同头可以学习局部搭配、长距离依赖、句法关系或其他模式。MHA 是后续 KV 共享方案的比较基准，但每个头都有独立 K/V，解码缓存开销也最大。

![多头注意力](assets/transformer/multi-head-attention.png)

## 3. 推理显存瓶颈：KV Cache

### 3.1 为什么需要缓存

自回归模型每一步只生成一个新 Token。如果每步都重新计算所有历史 Token 的 K/V，会产生大量重复工作。KV Cache 将每层历史 K/V 保存在显存中，新 Token 只需计算自己的查询和键值，再与历史缓存交互。

缓存降低了重复计算，却把压力转移到显存容量和带宽。其规模近似满足：

$$\text{KV Cache}\propto L\times n\times h_{kv}\times d_h\times b\times p$$

其中：

- $L$：Transformer 层数；
- $n$：缓存 Token 数；
- $h_{kv}$：KV 头数；
- $d_h$：每个头的维度；
- $b$：并发请求数；
- $p$：单个数值的字节数。

除架构外，上下文长度、批量并发、数据精度和分页管理都会显著影响实际占用。

![KV Cache 显存分析](assets/transformer/kv-cache-memory-infographic.png)

### 3.2 训练与推理的效率目标不同

训练阶段通常关注大规模矩阵乘法吞吐、并行度和中间激活；自回归推理则频繁访问历史缓存，序列越长，内存容量和带宽越容易成为瓶颈。因此：

- 训练更快的实现不一定解码更快；
- FLOPs 更少不一定端到端延迟更低；
- 并发增加会进一步放大 KV Cache 压力；
- 边缘设备还需要考虑统一内存、功耗和有限带宽。

## 4. KV Cache 压缩：从 MHA 到 MQA、GQA 与 MLA

### 4.1 多查询注意力

多查询注意力（Multi-Query Attention，MQA）保留多个查询头，但让所有查询头共享同一组 K/V。若有 $h$ 个查询头，理想情况下 KV Cache 可降至 MHA 的 $1/h$。

MQA 的优势是缓存极小、解码带宽需求低；代价是所有头读取相同的键值表示，可能削弱表示灵活性和模型质量。它适合显存容量或内存带宽极度受限的推理场景。

![多查询注意力](assets/transformer/multi-query-attention.png)

### 4.2 分组查询注意力

分组查询注意力（Grouped-Query Attention，GQA）把查询头划分为若干组，每组共享一个 KV 头。它位于 MHA 和 MQA 之间：

- KV 头数等于查询头数时，退化为 MHA；
- 只保留一个 KV 头时，退化为 MQA；
- 中间配置可以调节缓存与表达能力。

以 8 个查询头、2 个 KV 头为例，缓存约为 MHA 的 25%。GQA 因部署简单、折中稳定，被许多大模型采用。

![分组查询注意力](assets/transformer/grouped-query-attention-infographic.png)

### 4.3 多头潜在注意力

多头潜在注意力（Multi-Head Latent Attention，MLA）不直接缓存每个头完整的 K/V，而是缓存低维潜在表示和必要的位置信息，再通过升维投影恢复各头需要的内容。

相比简单共享，MLA 试图同时保留多头表达能力和较低缓存占用。其代价是投影、RoPE 处理和解码内核更复杂，实际收益依赖算子融合与工程实现。

![多头潜在注意力](assets/transformer/multi-head-latent-attention.png)

### 4.4 对比

| 方案 | 核心方法 | 主要收益 | 主要代价 |
| --- | --- | --- | --- |
| MHA | 每头独立 K/V | 表示能力完整，作为基准 | KV Cache 最大 |
| MQA | 全部查询头共享 K/V | 缓存和带宽开销最低 | 质量可能下降 |
| GQA | 分组共享 K/V | 缓存与效果的实用折中 | 仍需保存多组 KV |
| MLA | 缓存低维潜在表示 | 进一步压缩缓存并保留多头结构 | 投影与内核更复杂 |

## 5. 计算范围与访存优化

### 5.1 滑动窗口注意力

滑动窗口注意力只允许当前 Token 关注最近 $w$ 个位置，将完整下三角矩阵变为对角线附近的带状区域。其复杂度由 $O(n^2)$ 降为：

$$O(nw)$$

当 $w$ 固定时，总计算量随序列长度线性增长。单层只能直接访问局部信息，但多层堆叠后，信息可以逐层向远处传播。

该机制适合局部相关性较强的长序列，也常与少量全局注意力层组合，以恢复跨窗口直接检索能力。

![滑动窗口注意力](assets/transformer/sliding-window-attention.png)

### 5.2 FlashAttention

FlashAttention 的优化目标不是减少注意力数学运算，也不是近似 Softmax，而是减少高带宽内存（HBM）与片上 SRAM 之间的数据搬运。

其核心方法包括：

1. 将 Q、K、V 分块加载到 SRAM；
2. 在片上执行分块注意力计算；
3. 通过在线 Softmax 维护归一化状态并累积输出；
4. 只将最终结果写回 HBM，避免显式保存完整 $n\times n$ 注意力矩阵。

因此，FlashAttention 与标准注意力数学等价。它的加速来自更高的数据局部性、更少的显存读写和更好的硬件利用率，计算量本身并未因“分块”自动下降。

![FlashAttention](assets/transformer/flash-attention-infographic.png)

### 5.3 稀疏、分布式与去噪扩展

注意力架构还可以沿以下方向扩展：

- **Ring Attention**：在多个设备之间环形传递分块，以通信重叠扩展上下文。
- **Diff Attention**：通过两组注意力图相减抑制背景噪声。
- **NSA**：采用面向硬件的多路径稀疏机制。
- **MoBA**：通过路由选择相关历史块，减少全局计算。

这些方案说明，长上下文效率不仅取决于“每个头有多少 K/V”，还取决于稀疏模式是否规则、硬件是否易实现以及通信能否与计算重叠。

![Attention 10 大核心架构](assets/transformer/attention-architectures-overview.png)

## 6. 线性注意力的基本思想

### 6.1 从两两注意力到累积状态

标准注意力先计算 $QK^T$，再乘 $V$。核化线性注意力用特征映射 $\varphi$ 近似或替代 Softmax 核，并利用矩阵结合律：

$$\varphi(Q)\big(\varphi(K)^TV\big)$$

这样可以先累积键值外积，避免显式构造 $n\times n$ 矩阵。因果形式可维护：

$$S_t=S_{t-1}+\varphi(k_t)v_t^T$$

$$z_t=z_{t-1}+\varphi(k_t)$$

输出为：

$$o_t=\frac{\varphi(q_t)^TS_t}{\varphi(q_t)^Tz_t}$$

训练时可通过分块方式并行，推理时则表现为固定尺寸状态的循环更新。

![线性注意力](assets/transformer/linear-attention.png)

### 6.2 主要矛盾

线性注意力将全局历史压缩进有限状态，获得线性复杂度和常量状态推理，但也引入新的问题：

- **精度损失**：核近似不一定能复制 Softmax 的尖锐选择能力。
- **记忆干扰**：多个键值写入有限状态时可能相互覆盖。
- **遗忘能力不足**：纯累加无法主动删除过时内容。
- **硬件效率**：循环更新虽然复杂度低，却可能无法充分利用 GPU 矩阵计算单元。

后续架构可以看作对这些问题的不同回答。

![线性注意力 9 大架构](assets/transformer/linear-attention-architectures-overview.png)

## 7. 代表性线性序列建模架构

### 7.1 Linear Transformer：核映射与结合律

Linear Transformer 使用正特征映射 $\varphi(x)=\operatorname{elu}(x)+1$，把 Softmax 注意力改写为可递推形式。其复杂度从 $O(n^2)$ 降为 $O(n)$，推理可转换为固定状态 RNN。

局限在于没有显式遗忘机制，状态容易累积和饱和，精确检索能力有限。

### 7.2 RetNet：固定指数衰减

RetNet 用指数衰减替代 Softmax，状态更新为：

$$S_t=\gamma S_{t-1}+k_t^Tv_t$$

同一数学形式支持：

- 并行训练；
- 循环推理；
- 分块计算。

固定衰减提供稳定的距离先验，但不能根据内容决定保留或遗忘，长距建模仍受限制。

### 7.3 RWKV：可并行训练的 RNN

RWKV 将 Time-mixing 与 Channel-mixing 分离，通过 Token Shift 融合相邻时间步，并使用通道级时间衰减的 WKV 机制。训练具有类 Transformer 的并行性，推理则退化为常量显存的 RNN。

其价值在于统一并行训练和轻量解码，适合端侧长对话等场景。

### 7.4 Mamba：输入依赖的选择性状态空间

Mamba 让离散步长和状态空间参数随输入变化，使模型能够根据内容选择保留或丢弃信息：

$$\Delta_t,B_t,C_t=f(x_t)$$

这种选择性克服了固定参数线性 SSM 的内容无关限制。配合硬件感知并行扫描，Mamba 在保持线性复杂度的同时提升序列建模能力。

![Mamba](assets/transformer/mamba-selective-state-space.png)

### 7.5 Mamba-2：状态空间对偶

Mamba-2 提出状态空间对偶（SSD），用半可分矩阵联系 SSM 与注意力，并将状态转移矩阵简化为标量衰减形式。计算可拆成：

- 块内矩阵乘法；
- 块间状态传递。

相比依赖扫描的实现，这更有利于利用 GPU Tensor Core，也统一了 SSM 和线性注意力的工程优化路径。

![Mamba-2](assets/transformer/mamba-2-state-space-duality.png)

### 7.6 GLA：数据依赖门控

门控线性注意力（GLA）在二维状态上引入数据依赖门控：

$$S_t=G_t\odot S_{t-1}+k_t^Tv_t$$

门控矩阵 $G_t$ 控制旧状态不同部分的保留程度。通过 I/O 感知分块算法，GLA 试图同时改善线性注意力精度与短、长序列上的实际速度。

![GLA](assets/transformer/gated-linear-attention.png)

### 7.7 Gated DeltaNet：定向擦除旧记忆

仅有门控衰减仍无法准确修改特定键对应的旧值。Gated DeltaNet 将全局门控与 Delta 学习规则结合，先减少旧预测误差，再写入新值：

$$S_t=\alpha_tS_{t-1}(I-\beta k_tk_t^T)+\beta v_tk_t^T$$

其核心是“选择性擦写”，而不只是整体衰减或不断累加。该设计针对有限状态中的键值冲突，增强上下文检索和精确回忆能力。

![Gated DeltaNet](assets/transformer/gated-deltanet.png)

### 7.8 Jamba：Attention、Mamba 与 MoE 混合

Jamba 采用层间交替结构：Mamba 层承担主要序列压缩，少量 Attention 层负责全局精确检索，部分层引入 MoE 扩展模型容量。

混合设计承认两种机制各有优势：

- SSM 擅长低成本序列压缩；
- Attention 擅长直接内容寻址；
- MoE 在控制激活计算量的同时增加参数容量。

![Jamba](assets/transformer/jamba-hybrid-architecture.png)

## 8. 架构演进与统一视角

这些架构可以沿“如何更新有限状态”形成一条演进路线：

| 架构 | 历史压缩方式 | 内容选择性 | 主要计算形态 |
| --- | --- | --- | --- |
| Linear Transformer | 累加键值外积 | 弱 | 核映射、循环状态 |
| RetNet | 固定指数衰减 | 无显式内容遗忘 | 并行、循环、分块 |
| RWKV | 通道级时间衰减 | 部分 | 并行训练、RNN 推理 |
| Mamba | 输入驱动 SSM 参数 | 强 | 选择性扫描 |
| Mamba-2 | SSD 半可分结构 | 强 | 块内矩阵乘、块间递推 |
| GLA | 数据依赖门控衰减 | 强 | 门控状态、分块计算 |
| Gated DeltaNet | 门控加 Delta 擦写 | 强且可定向 | 状态更新、WY 分块 |
| Jamba | Mamba 与 Attention 交替 | 混合 | 层间混合、MoE |

从统一视角看，注意力和 SSM 都在回答“如何读取历史”：

- 稠密 Attention 保留可显式访问的历史 K/V；
- 线性 Attention 将历史压缩为矩阵状态；
- SSM 通过动态系统递推历史；
- 混合架构在不同层使用不同历史访问方式。

因此，架构选择本质上是在**显式检索能力、状态压缩率、并行训练效率和硬件实现成本**之间权衡。

## 9. 面向边缘智能的选型建议

### 9.1 先判断瓶颈

| 观察到的瓶颈 | 优先方案 | 原因 |
| --- | --- | --- |
| KV Cache 占满显存 | GQA、MQA、MLA | 直接减少缓存表示 |
| 长上下文计算过慢 | 滑动窗口、块稀疏、线性架构 | 减少参与计算的历史范围 |
| GPU 利用率低、显存读写高 | FlashAttention | 减少 HBM 与 SRAM 间搬运 |
| 单步解码状态必须很小 | RWKV、Mamba 类、线性注意力 | 固定尺寸循环状态 |
| 长上下文仍需精确检索 | GQA + Attention、Jamba 类混合 | 保留直接内容寻址能力 |

![五种注意力方案选择指南](assets/transformer/attention-optimization-selection-guide.png)

### 9.2 不要只看理论复杂度

边缘部署需要实测以下指标：

1. **首 Token 延迟**：预填充阶段的计算和内存开销。
2. **每 Token 延迟**：解码阶段是否受缓存带宽或循环依赖限制。
3. **峰值内存**：权重、KV Cache、激活和运行时工作区共同决定。
4. **上下文扩展曲线**：延迟和内存随长度增长是否稳定。
5. **并发能力**：单请求优势可能在多请求下被缓存放大。
6. **任务质量**：尤其关注精确复制、检索、长文档问答和指令遵循。
7. **算子成熟度**：目标设备是否具备高效分块、扫描、量化和融合内核。

### 9.3 推荐实践路径

- **通用稳妥方案**：以 GQA 为 KV 缓存折中，配合 FlashAttention 和必要的量化。
- **显存极受限方案**：考虑 MQA 或更激进的 KV 压缩，但必须验证质量。
- **长序列局部任务**：使用滑动窗口，并按需加入少量全局层。
- **持续流式输入**：优先评估 RWKV、Mamba、GLA 等固定状态架构。
- **长上下文精确检索**：优先保留部分 Attention，或采用混合架构。
- **资源受限设备**：选择已有成熟后端支持的架构，避免理论高效但缺少目标平台内核的方案。

## 10. 总结

标准注意力以两两交互换取灵活的内容寻址，其成本集中体现为二次计算和 KV Cache。MQA、GQA、MLA 压缩缓存，滑动窗口减少可见范围，FlashAttention 降低数据搬运，它们分别解决不同瓶颈。

线性注意力和状态空间模型进一步把历史压缩为可递推状态。Linear Transformer 解决复杂度问题，RetNet 引入固定衰减，RWKV 统一并行训练与 RNN 推理，Mamba 加入内容选择性，Mamba-2 改善矩阵计算效率，GLA 引入数据依赖门控，Gated DeltaNet 增强定向擦写，Jamba 则通过混合层兼顾压缩与精确检索。

面向实际系统，合理策略不是寻找单一“最强注意力”，而是根据上下文长度、检索需求、内存容量、带宽、并发和目标硬件组合机制。未来架构的重要方向仍将是：更高效的状态更新、更可靠的长期记忆、更友好的硬件计算图，以及压缩记忆与显式检索之间的动态协同。

## 参考资料与图解索引

### 论文

1. Katharopoulos et al. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*. ICML 2020. [arXiv:2006.16236](https://arxiv.org/abs/2006.16236)
2. Sun et al. *Retentive Network: A Successor to Transformer for Large Language Models*. 2023. [arXiv:2307.08621](https://arxiv.org/abs/2307.08621)
3. Peng et al. *RWKV: Reinventing RNNs for the Transformer Era*. EMNLP 2023. [arXiv:2305.13048](https://arxiv.org/abs/2305.13048)
4. Gu & Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. 2023. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
5. Dao & Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*. ICML 2024. [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
6. Yang et al. *Gated Linear Attention Transformers with Hardware-Efficient Training*. ICML 2024. [arXiv:2312.06635](https://arxiv.org/abs/2312.06635)
7. Lieber et al. *Jamba: A Hybrid Transformer-Mamba Language Model*. 2024. [arXiv:2403.19887](https://arxiv.org/abs/2403.19887)
8. Yang et al. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)

### 本地图解文档

- [8 种注意力机制](assets/transformer/attention-mechanisms-overview.md)
- [自注意力](assets/transformer/self-attention.md)
- [交叉注意力](assets/transformer/cross-attention.md)
- [多头注意力](assets/transformer/multi-head-attention.md)
- [多查询注意力](assets/transformer/multi-query-attention.md)
- [分组查询注意力](assets/transformer/grouped-query-attention-infographic.md)
- [多头潜在注意力](assets/transformer/multi-head-latent-attention.md)
- [KV Cache 显存分析](assets/transformer/kv-cache-memory-infographic.md)
- [滑动窗口注意力](assets/transformer/sliding-window-attention.md)
- [FlashAttention](assets/transformer/flash-attention-infographic.md)
- [线性注意力](assets/transformer/linear-attention.md)
- [Linear Transformer](assets/transformer/linear-transformer.md)
- [RetNet](assets/transformer/retnet.md)
- [RWKV](assets/transformer/rwkv.md)
- [Mamba](assets/transformer/mamba-selective-state-space.md)
- [Mamba-2](assets/transformer/mamba-2-state-space-duality.md)
- [GLA](assets/transformer/gated-linear-attention.md)
- [Gated DeltaNet](assets/transformer/gated-deltanet.md)
- [Jamba](assets/transformer/jamba-hybrid-architecture.md)
