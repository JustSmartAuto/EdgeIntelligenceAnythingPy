# 大模型的显存被谁吃掉了：先看懂 KV Cache

## 什么是 KV Cache

模型逐个生成 Token 时，会把历史 Token 的 Key 和 Value 缓存在显存中，避免每一步都重新计算。

上下文越长、层数越多、并发越高，KV Cache 通常越大。模型生成过程中真正先达到显存上限的，常常是缓存而不是参数。

## 自回归生成过程中的缓存

- `K cache`：保存每个历史 Token 的 Key。
- `V cache`：保存每个历史 Token 的 Value。
- 每增加一个 Token，缓存中的历史向量就增加一组。
- Transformer 的每一层都需要保存相应缓存。
- 序列长度越长，缓存越大。

## 影响 KV Cache 大小的因素

$$\text{KV Cache}\propto\text{层数}\times\text{Token 数}\times\text{KV 头数}\times\text{并发量}$$

- **层数**：Transformer 层数越多，缓存越大。
- **Token 数**：上下文越长、历史 Token 越多，缓存越大。
- **KV 头数**：每个 Token 需要保存的向量越多，缓存越大。
- **并发量**：同时处理的请求越多，缓存越大。
