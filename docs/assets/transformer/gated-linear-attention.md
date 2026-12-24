# GLA（Gated Linear Attention）

- **机构**：MIT / IBM
- **论文**：arXiv:2312.06635，ICML 2024
- **作者**：Yang et al.

给二维矩阵状态引入数据依赖门控，用 I/O 感知分块算法实现高于 FlashAttention-2 的速度。

## 1. 线性化痛点

普通线性注意力精度弱于 Softmax，且现有实现缺乏 I/O 感知。显存搬运开销大，短序列实际速度反而慢于 FlashAttention-2。

## 2. 状态更新机制

以数据依赖门控矩阵 $G_t$ 动态缩放二维状态：

$$S_t=G_t\odot S_{t-1}+k_t^Tv_t$$

其中 $\odot$ 表示逐元素乘法。配套 FlashLinearAttention 分块算法，权衡显存搬运和并行度。

## 3. 长序列收益

- 1K 短序列单层即可快过 FlashAttention-2。
- 训练吞吐超过同级 Mamba。
- 2K 训练可稳健外推至 20K+，困惑度几乎无退化。
- 复杂度为 $O(N)$。
