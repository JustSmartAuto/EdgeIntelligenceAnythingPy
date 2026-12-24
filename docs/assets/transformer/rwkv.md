# RWKV

- **机构/社区**：RWKV / EleutherAI
- **论文**：arXiv:2305.13048，EMNLP 2023
- **作者**：Peng et al.

以 WKV 线性注意力重构循环网络，实现类 Transformer 并行训练和纯 RNN 常量推理。

## 1. 线性化痛点

经典 RNN 推理省显存，却难以并行扩展，长期落后于 Transformer；直接采用线性注意力又常在语言建模精度上掉队。

## 2. 状态更新机制

- 拆分 **Time-mixing** 和 **Channel-mixing**。
- 借助 **Token Shift** 融合相邻时间步的信息。
- WKV 使用通道级时间衰减 $w$ 加权历史键值，训练可以并行。
- 推理时退化为纯 RNN。

图中输入包括 $R,W,K,V$，经 Token Shift 后进入 Time-mixing WKV，再与 Channel-mixing 路径组合。

## 3. 长序列收益

- 推理为 $O(1)$ 计算和常量显存。
- 首次将密集 RNN 扩展至 14B 参数。
- 精度对齐同级 Transformer，适合端侧长对话。
