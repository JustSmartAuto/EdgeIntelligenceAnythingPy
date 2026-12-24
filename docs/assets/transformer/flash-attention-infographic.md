# FlashAttention：少搬数据，不少算答案

## 核心思路

FlashAttention 没有改变注意力的数学结果，而是优化计算过程和 GPU 访存。它把 Q、K、V 分块搬进片上 SRAM，边计算 Softmax 边累积输出，从而减少 HBM 读写。

## 计算流程

1. **HBM（大但慢）**：存放完整的 Q、K、V。
2. **分块加载**：将 Q、K、V 的小块（tile）搬入片上 SRAM。
3. **SRAM（小但快）**：执行在线 Softmax，并在线累积输出。
4. **写回结果**：按块将最终输出 $O$ 写回 HBM，避免中间大矩阵的读写。

输出仍为：

$$O=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt d}\right)V$$

## 特点与收益

- **结果精确**：与标准注意力数学等价，不改变模型效果。
- **减少显存搬运**：只搬运 Q、K、V 的小块，大幅降低 HBM 读写次数。
- **不显式保存完整注意力矩阵**：不在 HBM 中构造 $N\times N$ 矩阵，而是分块计算、在线 Softmax、边算边累积输出。
- **速度提升来自 IO 优化**：计算量（FLOPs）没有减少，但显存读写更少、GPU 利用率更高，整体速度通常更快。

FlashAttention 是精确注意力的实现优化，而非近似算法。
