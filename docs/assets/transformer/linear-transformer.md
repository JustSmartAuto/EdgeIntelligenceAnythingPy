# Linear Transformer

- **机构**：Idiap / EPFL
- **论文**：arXiv:2006.16236，ICML 2020
- **作者**：Katharopoulos et al.

用核特征映射拆解 Softmax，依靠矩阵结合律把二次注意力改写为线性递推。

## 1. 线性化痛点

标准 Softmax 强耦合 $QK^T$，训练算力和显存随序列长度 $N$ 平方膨胀；长序列推理必须缓存全量 KV，延迟陡增。

标准计算为 $(QK^T)V$。引入核映射 $\varphi(Q),\varphi(K)$ 后，可改变结合顺序。

## 2. 状态更新机制

引入正核映射：

$$\varphi(x)=\operatorname{elu}(x)+1$$

替代指数核，先累加外积：

$$S_t=S_{t-1}+\varphi(k_t)v_t^T$$

计算顺序由 $(QK^T)V$ 改为 $Q(K^TV)$，推理等价于固定尺寸的 RNN 状态更新，并结合归一化向量 $z_t$ 逐步递推。

## 3. 长序列收益

- 复杂度由 $O(N^2)$ 降至 $O(N)$。
- 超长序列自回归最高提速 4000 倍。
- 缺点是没有遗忘门，状态容易饱和失真。
