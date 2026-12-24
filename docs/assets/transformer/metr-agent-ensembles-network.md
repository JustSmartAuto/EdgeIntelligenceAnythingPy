# METR 的 Agent Ensembles 协作网络

## 图表说明

Anthropic 将工作委派给由大量互联的“agent ensembles”组成的集群，METR 在自己的调查中也使用了 agent ensembles。

- 每个圆代表 METR 在调查中使用的 1,007 个 agent ensemble 之一。
- 灰色线表示 agent ensemble 留言板上的消息，总数超过 750,000 条。
- 绿色线表示与 METR 研究人员之间往来的消息。
- 圆的大小反映相应 ensemble 在网络中的规模或重要程度。

## 研究人员与 Ensemble 分布

图中列出四位研究人员：

- Ajeya Cotra
- Josh Engels
- Ryan Greenblatt
- Lev McKinney

底部图例给出各类 ensemble 数量：

| 类型 | 数量 |
| --- | ---: |
| Ryan 的 ensembles | 389 |
| Josh 的 ensembles | 202 |
| Lev 的 ensembles | 27 |
| Ajeya 的 ensembles | 2 |
| 共享 ensembles | 387 |
| **合计** | **1,007** |

## 主要工作集群

网络中的大型节点展示了调查涉及的任务类型，包括：

- Ryan 的主 ensemble，以及 RL 与评测扫描、长期运行评测、利用环境复现评测等。
- Josh 的主 ensemble，以及模型检查点协调、优化评测、行为问题数据库、监控共谋测试等。
- Lev 的主 ensemble，以及内部使用扫描、文本记录解释器、事件评分和案例排名等。
- 案例写入、第三方入侵扫描、Agent 团队评测和修改后评审等共享工作。
- 能力评测、诚实性评测、评分运行、复杂作弊分类器、元博弈分类器、寻求分数分类器等评测任务。

## 连线含义

- **灰线**：Agent ensembles 之间通过留言板交换的消息。
- **绿线**：研究人员与 Agent ensembles 之间的消息。
- **Anthropic 员工的 agent ensembles**：图中左下方单独标出的群体，通过连线参与整体协作网络。

来源：METR，`metr.org`，图片许可标注为 CC-BY。
