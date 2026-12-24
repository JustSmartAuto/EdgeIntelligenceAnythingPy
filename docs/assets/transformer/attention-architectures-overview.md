# Attention 10 大核心架构

主线包括 KV 缓存压缩、IO 硬件感知和稀疏长上下文演进。

## 架构总览

| 架构 | 核心机制 |
| --- | --- |
| MHA | 多头并行全连接 |
| MQA | 全头共享单 KV |
| GQA | 分组共享 KV 头 |
| FlashAttention | 片上 SRAM 分块 |
| Sliding Window | 定长滑窗堆叠感受野 |
| Ring Attention | 多卡块环掩盖通信 |
| MLA | 低秩潜向量压缩 KV |
| Diff Attention | 双图相减滤除背景噪声 |
| NSA | 三路硬件对齐稀疏 |
| MoBA | 通过 MoE 路由选择历史块 |

## 机制类别

- **Q/K/V 主干**：MHA 等标准注意力结构。
- **KV 压缩**：MQA、GQA、MLA。
- **分块通信**：FlashAttention、Ring Attention。
- **稀疏去噪**：Sliding Window、Diff Attention、NSA、MoBA。
