# 启发式学习（Heuristic Learning）完整整理：设计逻辑、文章全文与参考代码

> 整理日期：2026-12-27
> 来源目录：`启发式学习HL_2612271532`（2026-12-27 15:32 快照）
> 原始文章：https://warmwater.dev/blog/heuristic-learning-code-as-policy/ （一定要配温开水，2026-05-29）
> 上游项目：https://github.com/Trinkle23897/learning-beyond-gradients （Jiayi Weng，*Learning Beyond Gradients*）
>
> 本文把该快照的**完整文章内容**转写为 Markdown，并系统整理其**全部代码与实验资产**。原始网页快照、原始 ZIP 包、完整上游工程与提取出的配图均保存在 `reference/learning-beyond-gradients-HL_2612271532/`，本文件可作为一站式阅读入口。

## 目录

- [一、原始资料清单与目录映射](#一原始资料清单与目录映射)
- [二、文章全文：不训练神经网路也能打出理论最高分](#二文章全文不训练神经网路也能打出理论最高分)
- [三、参考工程总览与代码结构](#三参考工程总览与代码结构)
- [四、核心代码摘录](#四核心代码摘录)
- [五、实验结果与复现入口](#五实验结果与复现入口)
- [六、完整文件索引](#六完整文件索引)
- [七、与本项目（EdgeIntelligenceAnythingPy）的关联](#七与本项目edgeintelligenceanythingpy的关联)

---

## 一、原始资料清单与目录映射

| 源内容 | 归入位置 | 说明 |
| --- | --- | --- |
| `不训练神经网路也能打出理论最高分：Heuristic Learning 的设计逻辑｜ 一定要配温开水 (2026_12_27 15：26：42).html` | `reference/learning-beyond-gradients-HL_2612271532/` | SingleFile 完整网页快照（含样式与内嵌图片） |
| `learning-beyond-gradients-main/` | `reference/learning-beyond-gradients-HL_2612271532/learning-beyond-gradients-main/` | 上游完整代码、数据、图表、视频与双语文章源码（128 个文件） |
| `learning-beyond-gradients-main.zip` | `reference/learning-beyond-gradients-HL_2612271532/` | 原始 27 MB 压缩包，保留用于校验 |
| 文章内嵌配图 | `reference/learning-beyond-gradients-HL_2612271532/article_assets/` | 由 HTML base64 提取，供本文直接引用 |

快照总体积约 68 MB，其中视频（mp4）、演示图（png）与实验日志（jsonl/csv）占主要部分；纯代码文件约 40 个，覆盖 Atari、MuJoCo、VizDoom 与 Heuristic Learning Benchmark 四条实验线；快照合计 131 个文件（含提取出的文章配图）。

---

## 二、文章全文：不训练神经网路也能打出理论最高分

![文章](../../reference/learning-beyond-gradients-HL_2612271532/article_assets/article_img_1.png)

## 不训练神经网路也能打出理论最高分：Heuristic Learning 的设计逻辑

> 原文：https://warmwater.dev/blog/heuristic-learning-code-as-policy/ · 2026-05-29 · 一定要配温开水

### 精华版

| 维度 | Deep RL | Heuristic Learning |
| --- | --- | --- |
| Policy | 神经网路参数 | 程式码（规则、状态机、MPC、宏动作） |
| 更新 | Gradient descent | Coding agent 直接修改程式码 |
| 记忆 | Replay buffer（隐式，会被覆盖） | 显式记录trials、logs、失败原因、版本diff |
| 遗忘问题 | 灾难性遗忘，无法根本解决 | 转化为工程问题：旧能力固化为regression tests |
| 可解释性 | 几乎没有 | 程式码可翻译成人话，可以code review |
- **Deep RL**：用梯度下降调整神经网路参数，透过大量样本逼近最优策略，但学新任务时必然破坏旧能力，且策略无法被人直接读懂。

- **Heuristic Learning（HL）**：用程式码作为policy，由coding agent 持续修改程式码代替反向传播，旧能力被写进regression tests 而不靠模型记忆，但受制于程式码的表达能力上限。
**为什么HL 现在才有意义？**
不是heuristic 以前没用，而是人工维护的成本太高——加一条规则修好case A，case B 坏了，如此反覆，最后没人敢动这份程式码。 Coding agent 改变了这个成本曲线：同样一次失败，修复快10 倍，让原本不值得长期维护的heuristic 系统重新值得了。
**HL 的边界在哪？**
程式码的表达能力就是上限。控制任务（Breakout、Ant）和逻辑推理，HL 表现强；复杂感知任务（ImageNet、视觉QA）纯程式码根本写不出来，需要神经网路。
**HL + NN 怎么结合？**
最有希望的方向是System 1/2 分工：浅层NN 处理快速感知，Heuristic System 处理线上决策和规则维护，LLM agent 周期性分析失败并更新两者。核心挑战在于HL 产生的特定分布数据，可能在更新LLM 时破坏其通用能力。
**HL 和AutoResearch 的差异是什么？**
AutoResearch 是在固定时间窗口大量搜寻策略，有明确的evaluation function，目标是找到当下最好的答案。 HL 是持续迭代维护一个会生长的系统，没有「结束点」，格言是「任何可以被持续迭代的，都开始能被解决」，对应RLVR 的「任何可以被验证的，都开始能被解决」。

---

> 以下是完整版，按需取用。

### 一个不应该发生的分数
EnvPool 是一个高效能的RL ​​环境实作library。 Weng 在维护它的时候，需要持续验证每个游戏环境的正确性，但真正跑RL training 太贵——用神经网路验每个CI 的成本太高。他的解法很直接：用codex 写一个便宜的policy，只要能得分就好，不需要接近最优。
没想到，c​​odex 把Breakout 打到了864 分。理论最高分。
这个过程是渐进的：387 → 507 → 839 → 864。每次迭代，程式码就长大一点。到最后，那个policy 已经有动作侦测器、球的落点预测、卡住循环侦测、回归测试、影片回放系统。它不再是「一个策略函数」，而是一套完整的软体系统，有测试、有记忆、有诊断工具。
codex 做的事情，和训练神经网路根本不同。它在持续修改程式码，而程式码是它唯一的policy。
同样的现象也出现在其他环境：MuJoCo Ant 打出6000+，纯Python 程式策略学会了节律步态；MuJoCo HalfCheetah 5 局均值11836.7，靠可解释的步态规则加在线规划；VizDoom D3 Battle 用纯cv2/NumPy 萤幕CV，完全不训练神经网路，mean=557.0。 Atari 57 全套评测在固定环境交互步数下，中位数HNS 在1M steps 附近已远高于PPO。

---

### 什么是Heuristic Learning，什么是Heuristic System
Weng 把这个观察整理成一个概念框架。**Heuristic Learning（HL）**是一个学习过程，有六个核心特征：

1. Policy 由程式码构成（规则、状态机、controller、宏动作），不是神经网路参数

1. 和Deep RL 共享同样的闭环（state → action → feedback → update），但更新对象是程式码而不是梯度

1. Feedback 可以来自环境reward、testcase 通过/失败、执行日志、影片回放、人类意见——不只是一个纯量reward

1. 更新不用反向传播，由coding agent 直接修改policy、状态侦测器、测试或memory

1. HL 是过程，**Heuristic System（HS）**是被长期维护的对象

1. HS 不只是一个policy 函数，而是一整套系统
HS 的组成：

```plaintext
Heuristic System
├── 程式策略（Program Policy） ← 規則、狀態機、controller、MPC、宏動作
├── 狀態表示（State Representation） ← 變數、偵測器、快取
├── 反饋入口（Feedback Channel） ← 環境 reward、tests、logs、回放、人類反饋
├── 實驗記錄（Experiment Records） ← trials、summary、失敗原因
├── 回放/測試（Replay / Tests） ← golden trace、固定 seed 回放、regression tests
├── Memory ← 跨輪次的策略筆記
└── 更新機制（Update Mechanism） ← coding agent 執行的修改管線
```
判断是不是HS 的标准很明确：「规则+ 反馈入口+ 历史+ 下一轮更新机制」全部接起来，才算HS。单条规则不够。

---

### 维护成本曲线：为什么以前heuristic 没发展起来
「用程式码作为策略」的想法在学术界叫**Programmatic RL**，已讨论多年。 PROPEL（2019）、LEAPS（2021）、HPRL（ICML 2023）都在研究这个方向，学术共识是程式化策略的可解释性和可形式化验证性确实比神经策略好。
为什么没有大规模被采用？因为**人工维护heuristic 的死亡螺旋**：

```plaintext
Day 1：加一條規則修 case A ✓
Day 2：發現 case B 被修壞了 ✗
Day 3：加一個 if 修 B ✓
Day 4：C 又壞了 ✗
...
Day N：沒人敢刪了，沒人搞得清楚，系統腐化
```
问题不在heuristic 没用，在**没人力养得起**。这和工业革命前的手工纺纱一样：原理没问题，规模一大就崩。
Coding agent 改变了这个成本曲线。 Weng 用的比喻是工业革命：纺织机不是发明了纺纱，而是让同样人力可以产出10 倍。 Coding agent 对heuristic 系统做的事情一样——同样一次失败，修复快10 倍，让过去那套「以前不值得长期维护的heuristic」，现在突然值得了。
Weng 的核心贡献正是在这里：他论证的不是heuristic 的原理，而是**一条新的工程路径**——把coding agent 当成可以持续浇灌HS 的营养管道。

---

### 灾难性遗忘：从ML 问题变成工程问题
Deep RL 最难解的问题之一是灾难性遗忘（Catastrophic Forgetting）——模型学了新任务之后，旧任务的能力会退化。 EWC、PNN、replay buffer 都是patch，没有根本解决。
HL 的处理方式不是「解决」这个问题，而是**把它转化成一个工程问题**：

```plaintext
Deep RL 的處理方式：
  用正則化（EWC、dropout）防止模型參數漂移
  → 但模型記住能力的方式是不透明的，退化是靜默的
HL 的處理方式：
  舊能力直接寫成 regression tests + golden traces + replay
  → 能力存在哪裡是明確的；能力壞掉了，test 會告訴你
```
Breakout 策略的演进轨迹说明了这个机制如何运作：

```plaintext
初始版本：「球在左邊就往左，球在右邊就往右」
 ↓ 遇到球速過快失敗
加入落點預測
 ↓ 遇到卡住循環
加入卡住偵測 + 跳出邏輯
 ↓ 加了新功能但舊場景壞掉
加入 regression tests
 ↓ 有了測試後可以安全繼續迭代
球偵測 + 擋板偵測 + 落點預測 + 卡住偵測 + tests + video replay
 ↓
864 分（理論最高分）
```
每次「旧能力坏掉」，不是在找模型为什么遗忘，而是在把失败模式写进测试。工程师熟悉这个流程——这就是维护一个有测试的软体系统的标准做法。把ML 问题转化成工程问题，是HL 的核心机制之一。

---

### Heuristic System 为什么需要同时吸收反馈和压缩历史？
健康的Heuristic System 需要两件事同时在做：
**操作一：吸收反馈（Absorb Feedback）**
把新失败、新日志、新reward 写回系统。每次迭代之后，把观察到的模式记录下来。这是HS 的「学习」。
**操作二：压缩历史（Compress History）**
把一堆局部补丁折回更简单、更可维护的表示。把多个patch 重构成一个更简洁的模组；把旧的失败模式提升为统一的侦测逻辑；而不是堆积if-else。这是HS 的「泛化」。
只做第一个操作，不做第二个：

```plaintext
只增長不壓縮的 HS ← Big Ball of Mud（大泥球）
特徵：記住了很多東西，但記住方式太差
後果：沒人敢動，腐化速度越來越快
```
和神经网路的过拟合不同，HS 的过拟合也有工程解法——简化+ 回归+ multi-seed 验证形成一种工程正则化。但这需要coding agent 有能力做「重构」而不只是「添加」。这对agent 的能力要求比单纯的功能添加高得多。

---

### 范式演进：HL 在哪个位置
Weng 把HL 放在这个脉络里理解：

```plaintext
Pretraining
 ↓ 知道很多，但不聽話
RLHF
 ↓ 聽話了，但只能靠人類偏好訊號
Large-scale RL / RLVR
 ↓ 可驗證的問題都開始能被解決
 格言：Anything verifiable becomes solvable
Heuristic Learning（？）
 格言：Anything continuously iterable becomes solvable
```
RLVR 的边界是：问题必须有明确的verifier（数学答案对不对、程式码能不能执行）。 HL 的边界更宽松：系统只需要有持续迭代的环境，不需要知道「正确答案」，只需要知道「好不好」。
「任何可以被持续迭代的，都开始能被解决」——这是HL 的核心赌注。
这个格言不是在主张HL 比Deep RL 强，而是在描述一条**平行的路径**：深度学习是把能力固化进参数（offline learning），HL 是把能力固化进可持续更新的程式码系统（online + continual）。两条路解决不同的问题，也有不同的边界。

---

### Heuristic Learning 的边界在哪里？
作者自己说得很清楚：「我想不出有个agent 能搓出一个纯Python code、不用神经网路去解决ImageNet。」
HL 受制于程式码的表达能力：

| 任务类型 | HL 适用性 |
| --- | --- |
| 明确规则可表达的控制任务（Ant, Breakout） | 强 |
| 逻辑推理+ 搜索 | 强 |
| 感知+ 规则组合（VizDoom, cv2 trick） | 中等 |
| 复杂感知任务（ImageNet, 视觉QA） | 不适用，纯程式码表达不了 |
| 长程语言理解 | 不适用，需要NN |
Atari 57 的评测结果也有反例：Montezuma 只到400 分，靠86 个宏动作基本开环执行。有些环境需要更强的程式形态——可组合的宏动作、可恢复的搜索状态、长期memory。普通if-else 解决不了所有问题，HL 有表达能力的天花板。
另一个上限是**Coupling Complexity**：HS 的复杂度受coding agent 的能力制约。 Agent 能理解多复杂的程式码，HS 才能长到多复杂。这让HL 的进展和coding agent 本身的能力曲线直接挂钩。

---

### HL + NN Hybrid：System 1/2 分工
最有希望的方向不是「HL 取代NN」，而是两者分工：
System 2（慢思考）LLM Agent — 分析失败、给HL 反馈、周期性用HL 资料更新自身↓ feedback / dataShallow NNSystem 1（感知）快速感知/ 分类 物体状态估计Heuristic SystemSystem 1（规则）线上决策规则 测试、回放 Memory、安全边界More HL ModulesSystem 1（扩展）任务级记忆 安全恢复三方角色各司其职：浅层NN 处理感知这件HL 做不好的事，HS 处理线上决策和规则维护，LLM agent 做慢思考的反馈分析。
以机器人为例，这个分工可以按时间尺度分层：

```plaintext
任務級 HL（Task-level） ← 目標分解、任務恢復、長期記憶
全身平衡 HL（Whole-body） ← 平衡控制、整體協調
肢體級 HL（Limb-level） ← 步態、接觸處理
關節級 HL（Joint-level） ← 安全控制、低延遲響應（最接近硬體）
```
低层负责安全和低延迟（不能等LLM），高层负责任务和长期记忆（可以慢一点）。 Coding agent 在这里不需要「懂得走路」，而是作为**更新管线**：失败影片+ 感测器数据→ coding agent 分析→ 改写程式码和参数→ 下一轮。
**核心挑战**是LLM 的更新问题：HL 持续在线生成特定任务的数据，如果周期性用这些数据更新LLM，特定分布可能破坏LLM 的通用能力——也就是说，灾难性遗忘这次发生在LLM 侧。这是经典的post-training 问题，有成熟的工程解法（课程学习、数据比例控制、EWC），但在HL+NN 场景中还没有标准答案。

---

### Heuristic Learning 怎么实作：HL Benchmark 的三个关键设计
[learning-beyond-gradients](https://github.com/Trinkle23897/learning-beyond-gradients) Weng 做了一个最小化的参考实作（learning-beyond-gradients），可以直接看到HL 理论的每一个概念怎么对应成程式码。
**Structural vs Scalar 区分**
HS 的修改分两种：Structural（改逻辑结构，加侦测器、加guard、改状态机）和Scalar（只调数值参数，改gain、改阈值）。两种修改分开记录，因为如果混在一起，无法判断是哪个因素让分数提升。`search.py`只做scalar search；coding agent 只做structural improvement。这个设计让「到底是结构改对了还是数字调对了」变成可以独立回答的问题。
**Append-Only Ledger**
`results/trials.jsonl`是HS 的memory，只能append，永不删除。每条记录强制包含`failure_analysis`和`next_hypothesis`——失败的试验也要留，不能偷偷删掉。 Ledger 不再只是分数记录，而是**诊断日志+ 假设记录**，下一轮的coding agent 可以直接读。
**三段Seed Split**
dev seeds 用于日常迭代，holdout seeds 冻结用于比较，audit seeds 最终只跑一次。`search.py`有硬性守门，不允许在holdout/audit seeds 上做搜索——对应理论中「固定seed 回放作为不可污染的golden traces」。
这个设计哲学和系列里提过的SkillOpt Skill Contract`(P,O,A,V,F)`很接近：已知失败方向（F）被显式列出，不是靠模型「记住」，而是写进系统结构里。

---
Agentic coding 不只改变了写程式码的速度，也改写了哪些程式码值得被长期拥有。 HL 的核心主张是：规则、测试、日志、memory 和补丁，从散落的工程材料，可以被组织成持续自我更新的Heuristic System——前提是有coding agent 作为不间断的维护管线。 RLVR 说「任何可以被验证的都开始能被解决」，HL 说「任何可以被持续迭代的都开始能被解决」。这是同一个方向的两条平行推进。

---

## 三、参考工程总览与代码结构

上游仓库 `learning-beyond-gradients` 是 *Learning Beyond Gradients* 一文的公开产物，提供可检查、可复现的代表性启发式策略与 HL Benchmark。运行依赖 EnvPool `1.1.1` 及对应的 Atari / MuJoCo / VizDoom 环境。

```text
learning-beyond-gradients-main/
├── README.md                              # 仓库总览、本地预览与复现说明
├── learning-beyond-gradient.md            # 文章中文源码（约 45 KB，含完整附录与复现命令）
├── learning-beyond-gradient.en.md         # 文章英文源码（约 48 KB）
├── learning-beyond-gradient.html          # 双语渲染页面（GitHub Pages 部署入口）
├── render_learning_beyond_gradient.py     # Markdown -> HTML 本地渲染器
├── requirements.txt                       # 渲染依赖
├── site/                                  # 页面模板、评论样式与脚本
├── .github/workflows/deploy-pages.yml     # GitHub Pages 自动部署
├── ig_*.png (×3)                          # 文章配图（base64 原图）
├── atari/
│   ├── pong/heuristic_pong.py             # Pong 纯规则策略
│   ├── breakout/                          # Breakout 策略（387 -> 507 -> 839 -> 864 满分）+ 试验记录 + 4 段回放视频
│   ├── montezuma/                         # Montezuma 探索策略、400 宏动作策略、ALE/状态图/档案搜索、探针图
│   └── atari57/                           # Atari57 聚合曲线、per-game HNS 对比 CSV/PNG、Codex 批量 prompt 模板
├── mujoco/
│   ├── ant/                               # Ant 策略 + 最小策略提取 + envpool XML + 试验记录 + 回放视频
│   └── halfcheetah/                       # HalfCheetah v5 策略、迭代日志（48 KB）、样本效率图
├── vizdoom/                               # D1 CV 医疗包策略、D3 CV 战斗策略、10-seed 35fps 录屏脚本与视频
└── heuristic_learning/                    # HL Benchmark 子工程（核心可审计实验框架）
    ├── Makefile / pyproject.toml / README.md
    ├── docs/iteration_notes.md            # Agent 改进循环与初始结构假设
    ├── hl_benchmark/
    │   ├── envs.py                        # 环境注册表、成功目标与已知失败模式
    │   ├── evaluate.py                    # 固定 seed 评估与 ledger 追加
    │   ├── ledger.py                      # append-only trial 账本与 summary.csv 生成
    │   ├── search.py                      # 仅 scalar 搜索，硬性禁止 holdout/audit seeds
    │   ├── report.py / deepdive_report.py # 报告与审计日志生成
    │   ├── summarize.py                   # 汇总入口
    │   ├── rl_baseline.py                 # 可选 SB3 / HuggingFace RL 基线
    │   └── policies/                      # base、factory 与 5 个环境的 initial/improved 策略
    ├── tests/                             # 可选 gym 环境与账本/报告/策略/搜索单元测试
    └── results/                           # trials.jsonl、summary.csv、final_report.md 等生成物
```

### 3.1 HL Benchmark 的三个关键设计

1. **Structural vs Scalar 分离**：`search.py` 只做数值参数搜索，coding agent 负责结构性改进（新增侦测器、guard、状态机），两类修改分别记账，避免混淆分数提升来源。
2. **Append-Only Ledger**：`results/trials.jsonl` 只追加不删除，每条记录强制包含 `failure_analysis` 与 `next_hypothesis`，失败试验同样保留，构成可供下一轮 agent 读取的诊断记忆。
3. **三段 Seed Split**：dev `0..19` 用于迭代，holdout `1000..1049` 冻结比较，audit `2000..2049` 仅最终跑一次；`search.py` 对 holdout/audit 做硬性守门。

### 3.2 环境套件与策略基线

| 环境 | 类别 | 成功目标 | 初始策略 | 已知失败模式 |
| --- | --- | --- | --- | --- |
| `CartPole-v1` | classic_control | 475.0 | 杆角度/角速度符号控制 | 杆稳定时小车漂移到轨道边缘；大角速度难恢复 |
| `MountainCar-v0` | classic_control | -110.0 | 顺速度方向能量泵送 | 左壁附近浪费动量；接近目标过早反向 |
| `Acrobot-v1` | classic_control | -100.0 | 基于连杆相位的摆起规则 | 接近竖直区能量注入失相；关节反转时机错误 |
| `LunarLander-v3` | box2d | 200.0 | PD 悬停与姿态控制 | 下降末期横向纠偏耗油；单腿触地后过度旋转 |
| `BipedalWalker-v3` | box2d | — | 开环步态 | 相位漂移；需接触相位重置与姿态恢复模式 |

每个环境均有 `random`、`initial`、`improved`、`tuned` 四类策略/对照；神经/RL 基线通过 `.[rl]` 可选依赖单独评估，不作为默认通过条件。

---

## 四、核心代码摘录

以下摘选自 `reference/learning-beyond-gradients-HL_2612271532/learning-beyond-gradients-main/`，用于快速理解审计账本、搜索守门、策略工厂与代表性启发式策略的写法。完整实现请直接查阅 reference 中对应源码。

### 4.1 策略工厂 `heuristic_learning/hl_benchmark/policies/factory.py`

```python
"""Policy factory for benchmark environments."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .acrobot import AcrobotConfig, AcrobotDecisionTreePolicy, AcrobotPolicy
from .base import BasePolicy, RandomPolicy
from .bipedal_walker import BipedalWalkerConfig, BipedalWalkerPolicy
from .cartpole import CartPoleConfig, CartPolePolicy
from .lunar_lander import LunarLanderConfig, LunarLanderPolicy
from .mountain_car import MountainCarConfig, MountainCarPolicy


def _config_from_dict(config_type: type[Any], values: dict[str, Any] | None) -> Any:
    base = config_type()
    if not values:
        return base
    valid = {key: value for key, value in values.items() if hasattr(base, key)}
    return replace(base, **valid)


def make_policy(
    env_id: str,
    policy_name: str,
    *,
    action_space: Any | None = None,
    config: dict[str, Any] | None = None,
) -> BasePolicy:
    """Build a policy by environment and version name."""

    if policy_name == "random":
        if action_space is None:
            raise ValueError("random policy requires an action_space")
        return RandomPolicy(action_space)

    tuned = policy_name == "tuned"
    structural = policy_name == "improved"
    if policy_name not in {"initial", "improved", "tuned", "tree"}:
        raise ValueError(f"unknown policy {policy_name!r}")

    if env_id == "CartPole-v1":
        return CartPolePolicy(
            _config_from_dict(CartPoleConfig, config),
            structural=structural and not tuned,
        )
    if env_id == "MountainCar-v0":
        return MountainCarPolicy(
            _config_from_dict(MountainCarConfig, config),
            structural=structural and not tuned,
        )
    if env_id == "Acrobot-v1":
        if policy_name == "tree":
            return AcrobotDecisionTreePolicy()
        acrobot_structural = structural and not tuned
        acrobot_config = (
            None if config is None and acrobot_structural else _config_from_dict(AcrobotConfig, config)
        )
        return AcrobotPolicy(
            acrobot_config,
            structural=acrobot_structural,
        )
    if env_id == "LunarLander-v3":
        return LunarLanderPolicy(
            _config_from_dict(LunarLanderConfig, config),
            structural=structural and not tuned,
        )
    if env_id == "BipedalWalker-v3":
        return BipedalWalkerPolicy(
            _config_from_dict(BipedalWalkerConfig, config),
            structural=structural and not tuned,
        )
    raise ValueError(f"no policy registered for {env_id!r}")
```

### 4.2 Append-Only 账本 `heuristic_learning/hl_benchmark/ledger.py`（节选）

```python
"""Append-only trial ledger utilities."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .envs import discover_runtime_metadata


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_LEDGER_PATH = RESULTS_DIR / "trials.jsonl"
DEFAULT_SUMMARY_PATH = RESULTS_DIR / "summary.csv"


REQUIRED_FIELDS = {
    "timestamp",
    "environment",
    "policy_version",
    "git_commit",
    "diff_identifier",
    "config",
    "seed_range",
    "episodes",
    "score_stats",
    "environment_steps",
    "wall_clock_seconds",
    "tests_run",
    "pass_fail",
    "change_summary",
    "failure_analysis",
    "next_hypothesis",
    "change_type",
    "agent_iterations",
    "code_edits",
    "llm_cost",
    "runtime_metadata",
}


def utc_now_iso() -> str:
    """Return an audit-friendly UTC timestamp."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unavailable"


def git_commit() -> str:
    """Return the current git commit hash or an explicit unavailable marker."""

    return _run_git(["rev-parse", "--short", "HEAD"])


def diff_identifier() -> str:
    """Return a short hash of the current working tree diff."""

    diff = _run_git(["diff", "--", "."])
    if diff == "unavailable":
        return "unavailable"
    if not diff:
        return "clean"
    return hashlib.sha256(diff.encode("utf-8")).hexdigest()[:12]


def llm_cost_from_env() -> dict[str, Any]:
    """Return LLM accounting fields when available, otherwise explicit markers."""

    return {
        "calls": "unavailable",
        "prompt_tokens": "unavailable",
        "completion_tokens": "unavailable",
        "total_tokens": "unavailable",
        "source": "not exposed by local runtime",
    }


def validate_entry(entry: dict[str, Any]) -> None:
    """Validate the stable trial-ledger schema."""

    missing = sorted(REQUIRED_FIELDS.difference(entry))
    if missing:
        raise ValueError(f"ledger entry missing required fields: {missing}")
    score_stats = entry["score_stats"]
    for key in ["mean", "std", "median", "min", "max"]:
        if key not in score_stats:
            raise ValueError(f"score_stats missing {key!r}")
    seed_range = entry["seed_range"]
    for key in ["split", "start", "stop_exclusive", "seeds"]:
        if key not in seed_range:
            raise ValueError(f"seed_range missing {key!r}")


def append_entry(path: Path, entry: dict[str, Any]) -> None:
    """Append one JSONL entry and never mutate older entries."""

    validate_entry(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
```

### 4.3 Scalar 搜索与 seed 守门 `heuristic_learning/hl_benchmark/search.py`（节选）

```python
"""Scalar/config search baseline kept separate from structural policy edits."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

from .envs import benchmark_env_ids
from .evaluate import evaluate_policy
from .ledger import DEFAULT_LEDGER_PATH, DEFAULT_SUMMARY_PATH


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def ensure_search_split_allowed(split: str) -> None:
    """Reject holdout-seed optimization."""

    if split in {"holdout", "audit"}:
        raise ValueError("scalar/config search may not use holdout or audit seeds")


def candidate_configs(env_id: str, *, max_candidates: int = 32) -> list[dict[str, Any]]:
    """Return bounded scalar-only candidate configs for an environment."""

    candidates: list[dict[str, Any]] = []
    if env_id == "CartPole-v1":
        for pole_velocity_gain, cart_position_gain, cart_velocity_gain in itertools.product(
            [0.25, 0.35, 0.50, 0.70],
            [0.00, 0.03, 0.06, 0.10],
            [0.00, 0.02],
        ):
            candidates.append(
                {
                    "pole_velocity_gain": pole_velocity_gain,
                    "cart_position_gain": cart_position_gain,
                    "cart_velocity_gain": cart_velocity_gain,
                }
            )
    elif env_id == "MountainCar-v0":
        for goal_commit_position, goal_commit_velocity, coast_velocity_window in itertools.product(
            [-0.35, -0.20, -0.05, 0.10],
            [-0.020, -0.012, -0.004, 0.0],
            [0.0, 0.004],
        ):
            candidates.append(
                {
                    "goal_commit_position": goal_commit_position,
                    "goal_commit_velocity": goal_commit_velocity,
                    "coast_velocity_window": coast_velocity_window,
                }
            )
    elif env_id == "Acrobot-v1":
        for velocity_gain_1, velocity_gain_2, phase_gain in itertools.product(
            [0.20, 0.35, 0.50, 0.60, 0.75, 0.90, 1.00, 1.20],
            [0.70, 0.90, 1.10, 1.30, 1.50, 1.60, 1.80],
            [0.20, 0.35, 0.50, 0.65, 0.80],
        ):
            candidates.append(
                {
                    "velocity_gain_1": velocity_gain_1,
                    "velocity_gain_2": velocity_gain_2,
                    "phase_gain": phase_gain,
                }
            )
    elif env_id == "LunarLander-v3":
        for angle_vx_gain, hover_y_gain, engine_deadband in itertools.product(
            [0.70, 1.00, 1.30, 1.60],
            [0.35, 0.50, 0.70, 0.90],
            [0.03, 0.05],
        ):
            candidates.append(
                {
                    "angle_vx_gain": angle_vx_gain,
                    "hover_y_gain": hover_y_gain,
                    "engine_deadband": engine_deadband,
                }
            )
    elif env_id == "BipedalWalker-v3":
        for gait_period, hip_amplitude, knee_drive in itertools.product(
            [36, 44, 48, 56],
            [0.45, 0.60, 0.75, 0.90],
            [0.55, 0.75],
        ):
            candidates.append(
                {
                    "gait_period": gait_period,
                    "hip_amplitude": hip_amplitude,
                    "knee_drive": knee_drive,
                }
            )
    else:
```

### 4.4 评估入口 `heuristic_learning/hl_benchmark/evaluate.py`（节选）

```python
"""Reproducible fixed-seed evaluation harness."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .envs import benchmark_env_ids, get_seeds, make_env
from .ledger import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_SUMMARY_PATH,
    append_entry,
    make_trial_entry,
    write_summary_csv,
)
from .policies import make_policy


DEFAULT_POLICIES = ["random", "initial", "improved"]


def _load_config(config_json: str | None) -> dict[str, Any] | None:
    if not config_json:
        return None
    maybe_path = Path(config_json)
    if maybe_path.exists():
        return json.loads(maybe_path.read_text(encoding="utf-8"))
    return json.loads(config_json)


def _score_stats(scores: list[float]) -> dict[str, float | None]:
    if not scores:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None}
    values = np.asarray(scores, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def evaluate_policy(
    *,
    env_id: str,
    policy_name: str,
    split: str = "dev",
    seed_start: int | None = None,
    episodes: int | None = None,
    config: dict[str, Any] | None = None,
    ledger_path: Path | None = DEFAULT_LEDGER_PATH,
    summary_path: Path | None = DEFAULT_SUMMARY_PATH,
    tests_run: list[str] | None = None,
    change_summary: str = "Evaluation run.",
    failure_analysis: str = "No failure observed.",
    next_hypothesis: str = "Compare fixed-seed statistics against baselines.",
    change_type: str = "structural policy improvement",
    agent_iterations: int = 0,
    code_edits: int = 0,
) -> dict[str, Any]:
    """Evaluate one policy on one fixed seed range and optionally append a ledger entry."""

    seeds = get_seeds(split, seed_start=seed_start, episodes=episodes)
    scores: list[float] = []
    per_episode: list[dict[str, Any]] = []
    environment_steps = 0
    started = time.perf_counter()
    pass_fail = "pass"
    error: str | None = None
    policy_config: dict[str, Any] = config or {}

    try:
        env = make_env(env_id)
        try:
            policy = make_policy(env_id, policy_name, action_space=env.action_space, config=config)
            policy_config = policy.config()
            for seed in seeds:
                if hasattr(env.action_space, "seed"):
                    env.action_space.seed(seed)
                policy.reset(seed)
                obs, _info = env.reset(seed=seed)
                score = 0.0
                steps = 0
                terminated = False
```

### 4.5 代表性策略入口：Breakout 与 VizDoom D3（文件头与核心结构）

`atari/breakout/heuristic_breakout.py`（1088 行）与 `vizdoom/heuristic_vizdoom_d3_cv.py`（1098 行）均为纯 Python/NumPy/cv2 规则系统，包含动作侦测、落点预测、卡住循环检测、状态机与回放。以下为文件头与主要函数签名：

```python
# Copyright 2021 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Play Atari Breakout with hand-written RAM or vision heuristics.

The policies do not use frame stacking or a trained model. The RAM policy
decodes ball/paddle coordinates from `info["ram"]`, while the vision policy
segments them directly from RGB pixels. Both estimate ball velocity from
consecutive states, reflect the trajectory against the side walls, and move the
paddle to the predicted interception point. When no ball is visible, they move
to a launch position and press FIRE.

Every script invocation appends one JSONL record to
`heuristic_breakout_trials.jsonl` and rewrites
`heuristic_breakout_trials_summary.csv` with cumulative sample counts so that
sample-efficiency curves can be plotted directly.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = SCRIPT_DIR / "heuristic_breakout_trials.jsonl"
DEFAULT_SUMMARY_PATH = SCRIPT_DIR / "heuristic_breakout_trials_summary.csv"


@dataclass(frozen=True)
class ActionMap:
    """Discrete action ids in Breakout's reduced action space."""

    noop: int = 0
    fire: int = 1
    right: int = 2
    left: int = 3
```

```python
import os
import tempfile

import cv2
import envpool.vizdoom as v
import envpool.vizdoom.registration  # noqa: F401
import numpy as np
from envpool.registration import make_gym

BASE = os.path.join(os.path.dirname(v.__file__), "maps")
ORIG_CFG = open(os.path.join(BASE, "D3_battle.cfg")).read()


def cfgfile(width=640, height=480, fmt="CRCGCB"):
    cfg = ORIG_CFG.replace("screen_resolution = RES_160X120", f"screen_resolution = RES_{width}X{height}")
    cfg = cfg.replace("screen_format = GRAY8", f"screen_format = {fmt}")
    cfg = cfg.replace("render_weapon = true", "render_weapon = false")
    cfg = cfg.replace("render_crosshair = true", "render_crosshair = false")
    custom = """available_buttons =
    {
        ATTACK
        SPEED
        MOVE_FORWARD
        MOVE_BACKWARD
        MOVE_RIGHT
        MOVE_LEFT
        TURN180
        TURN_LEFT_RIGHT_DELTA
    }

"""
    start = cfg.index("available_buttons")
    end = cfg.index("# Game variables")
    cfg = cfg[:start] + custom + cfg[end:]
    fd, path = tempfile.mkstemp(suffix=".cfg")
    os.close(fd)
    with open(path, "w") as f:
        f.write(cfg)
    return path


def image(obs):
    return obs.transpose(1, 2, 0)
```

---

## 五、实验结果与复现入口

### 5.1 文章与仓库报告的代表性结果

| 任务 | 结果 | 实现方式 |
| --- | --- | --- |
| Atari Breakout | **864（理论最高分）**，迭代路径 387 → 507 → 839 → 864 | 纯 Python 规则策略：动作侦测器、落点预测、卡住循环扰动、高速低位球处理 |
| MuJoCo Ant | 6000+ | 节律步态 + 姿态/接触控制 + residual MPC |
| MuJoCo HalfCheetah | 5 局均值 11836.7 | 可解释步态规则 + 在线规划 |
| VizDoom D3 Battle | 10 seeds `mean=557.0`、`min=440.0` | 纯 cv2/NumPy 屏幕 CV + 公开游戏变量（health/ammo/hit/damage），不读 WAD 地图或对象坐标 |
| VizDoom D1 Basic | 10 seeds `mean=0.9441`、`min=0.2900` | 仅 pip EnvPool + `render()` 像素 + `HEALTH`，亮度阈值/形态学/连通域找医疗包并分阶段拾取 |
| Atari Montezuma | 400 分（86 个宏动作，基本开环） | 状态图/档案/ALE 搜索 + 宏动作策略；文章将其列为 HL 表达能力边界的反例 |
| Atari57 全套 | 固定交互步数下中位数 HNS（~1M steps）远高于 PPO | 批量 Codex CLI 未监督运行，结果见 `atari/atari57/*.csv` |

### 5.2 常用复现命令

```bash
# 本地预览双语文章
cd reference/learning-beyond-gradients-HL_2612271532/learning-beyond-gradients-main
python3 -m http.server 8000
# 打开 http://127.0.0.1:8000/learning-beyond-gradient.html

# 重新渲染 HTML（需 requirements.txt 依赖）
python3 render_learning_beyond_gradient.py

# HL Benchmark 子工程
cd heuristic_learning
python3 -m pip install -e .            # Box2D 环境可加 gymnasium[box2d]
make test
make eval-env ENV=CartPole-v1 POLICY=initial SPLIT=dev
make eval-all SPLIT=dev
make search MAX_CANDIDATES=32
make final-eval
make report
make deepdive-report

# 代表性启发式策略（从仓库根目录执行，需 EnvPool 1.1.1）
python atari/pong/heuristic_pong.py
python atari/breakout/heuristic_breakout.py
python mujoco/ant/heuristic_ant.py --mujoco-xml-path mujoco/ant/ant_envpool.xml
python mujoco/halfcheetah/heuristic_halfcheetah_v5.py
python vizdoom/heuristic_vizdoom_d1_cv.py --episodes 10 --seed 0
python vizdoom/heuristic_vizdoom_d3_cv.py
python vizdoom/record_vizdoom_d3_cv.py
```

完整附录（含 387 / 507 / 839 三个中间节点的复现命令、Montezuma 400 回放与 Atari57 批量 prompt 用法）见 `learning-beyond-gradient.md` 的「附录：实验过程和复现入口」。

---

## 六、完整文件索引

以下列出 `reference/learning-beyond-gradients-HL_2612271532/` 中全部原始文件（含代码、数据、图表、视频与网页快照），共 131 个文件：

| 相对路径 | 大小 |
| --- | ---: |
| `article_assets/article_img_1.png` | 9.1 KB |
| `learning-beyond-gradients-main.zip` | 27.13 MB |
| `learning-beyond-gradients-main/.github/workflows/deploy-pages.yml` | 2.4 KB |
| `learning-beyond-gradients-main/.gitignore` | 0.1 KB |
| `learning-beyond-gradients-main/README.md` | 4.1 KB |
| `learning-beyond-gradients-main/atari/atari57/atari57_aggregate_curve_steps.csv` | 24.9 KB |
| `learning-beyond-gradients-main/atari/atari57/atari57_aggregate_curve_steps_median.csv` | 41.5 KB |
| `learning-beyond-gradients-main/atari/atari57/atari57_env_mode_summary.csv` | 17.8 KB |
| `learning-beyond-gradients-main/atari/atari57/atari57_hns_normalization_inferred.csv` | 2.5 KB |
| `learning-beyond-gradients-main/atari/atari57/atari57_openrl_sample_efficiency_context.png` | 202.7 KB |
| `learning-beyond-gradients-main/atari/atari57/atari57_per_game_hns_comparison.png` | 484.1 KB |
| `learning-beyond-gradients-main/atari/atari57/atari57_prompt_template.txt` | 6.7 KB |
| `learning-beyond-gradients-main/atari/atari57/openrl_atari57_hns_comparison_summary.csv` | 0.2 KB |
| `learning-beyond-gradients-main/atari/atari57/openrl_atari57_per_game_hns_comparison.csv` | 3.9 KB |
| `learning-beyond-gradients-main/atari/atari57/openrl_cleanrl_vs_baselines_atari_returns.csv` | 3.4 KB |
| `learning-beyond-gradients-main/atari/atari57/openrl_cleanrl_vs_baselines_hns.csv` | 2.9 KB |
| `learning-beyond-gradients-main/atari/breakout/heuristic_breakout.py` | 37.0 KB |
| `learning-beyond-gradients-main/atari/breakout/heuristic_breakout_ci3985ae2_score864_render210x160.mp4` | 3.47 MB |
| `learning-beyond-gradients-main/atari/breakout/heuristic_breakout_sample_efficiency.png` | 167.9 KB |
| `learning-beyond-gradients-main/atari/breakout/heuristic_breakout_score387_tunnel0_render210x160.mp4` | 1.35 MB |
| `learning-beyond-gradients-main/atari/breakout/heuristic_breakout_score507_stuckbreaker_render210x160.mp4` | 920.8 KB |
| `learning-beyond-gradients-main/atari/breakout/heuristic_breakout_score839_fastlead_render210x160.mp4` | 923.1 KB |
| `learning-beyond-gradients-main/atari/breakout/heuristic_breakout_trials.jsonl` | 53.0 KB |
| `learning-beyond-gradients-main/atari/breakout/heuristic_breakout_trials_summary.csv` | 12.8 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma.py` | 22.7 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_400_macros.json` | 5.8 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_400_metadata.json` | 1.2 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_400_policy.py` | 10.1 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_400_replay_result.json` | 0.3 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_400_source_trial.json` | 1.1 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_ale_state_search.py` | 20.9 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_archive_search.py` | 24.5 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_archive_trials.jsonl` | 2.02 MB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_archive_trials_summary.csv` | 10.8 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_state_graph_search.py` | 23.6 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_state_graph_trials.jsonl` | 174.9 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_state_graph_trials_summary.csv` | 0.9 KB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_trials.jsonl` | 1.55 MB |
| `learning-beyond-gradients-main/atari/montezuma/heuristic_montezuma_trials_summary.csv` | 276.6 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_400_render_seed10001.mp4` | 1.59 MB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_400_render_seed10001_frame0.png` | 5.2 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_400_render_seed10001_h264.mp4` | 162.4 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_400_render_seed10001_meta.json` | 0.4 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_action_probe_sheet.png` | 33.2 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_center_down64_left8_leftfire16.png` | 1.1 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_down90_lf10_render.png` | 1.1 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_down90_rf20.png` | 1.2 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_down90_rf20_r30.png` | 1.2 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_initial_frame.png` | 1.2 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_left_platform_x24.png` | 1.1 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_left_x24_y77_fire9.png` | 1.1 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_left_x24_y77_right40.png` | 1.2 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_left_x24_y77_rightfire40.png` | 1.1 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_right_x130.png` | 1.1 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_seq_down120.png` | 20.0 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_seq_down40_left30.png` | 10.6 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_seq_down52_lf4_noop20.png` | 27.5 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_seq_down56_lf4_noop20.png` | 31.0 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_seq_down60_lf4_noop20.png` | 31.6 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_seq_down75_lf4_noop16.png` | 32.2 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_seq_down80_lf10_noop16.png` | 37.5 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_seq_down80_lf4_noop16.png` | 37.0 KB |
| `learning-beyond-gradients-main/atari/montezuma/montezuma_x28_y156_falling.png` | 1.1 KB |
| `learning-beyond-gradients-main/atari/pong/heuristic_pong.py` | 25.9 KB |
| `learning-beyond-gradients-main/heuristic_learning/Makefile` | 0.9 KB |
| `learning-beyond-gradients-main/heuristic_learning/README.md` | 3.6 KB |
| `learning-beyond-gradients-main/heuristic_learning/docs/iteration_notes.md` | 1.6 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/__init__.py` | 0.2 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/deepdive_report.py` | 18.7 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/envs.py` | 7.2 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/evaluate.py` | 8.4 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/ledger.py` | 8.0 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/policies/__init__.py` | 0.8 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/policies/acrobot.py` | 4.8 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/policies/base.py` | 1.0 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/policies/bipedal_walker.py` | 6.7 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/policies/cartpole.py` | 1.8 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/policies/factory.py` | 2.5 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/policies/lunar_lander.py` | 2.6 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/policies/mountain_car.py` | 4.6 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/report.py` | 28.4 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/rl_baseline.py` | 17.7 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/search.py` | 7.5 KB |
| `learning-beyond-gradients-main/heuristic_learning/hl_benchmark/summarize.py` | 0.6 KB |
| `learning-beyond-gradients-main/heuristic_learning/pyproject.toml` | 0.6 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/acrobot_tree_policy.json` | 21.1 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/agent_deepdive_report.md` | 12.2 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/final_report.md` | 139.9 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/heuristic_policy_explainer.md` | 12.6 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/independent_codex_progress_review.md` | 5.7 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/search_best_Acrobot-v1.json` | 0.3 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/search_best_BipedalWalker-v3.json` | 0.2 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/search_best_CartPole-v1.json` | 0.3 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/search_best_LunarLander-v3.json` | 0.3 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/search_best_MountainCar-v0.json` | 0.2 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/summary.csv` | 255.1 KB |
| `learning-beyond-gradients-main/heuristic_learning/results/trials.jsonl` | 2.97 MB |
| `learning-beyond-gradients-main/heuristic_learning/tests/conftest.py` | 0.2 KB |
| `learning-beyond-gradients-main/heuristic_learning/tests/test_evaluate_optional_gym.py` | 2.6 KB |
| `learning-beyond-gradients-main/heuristic_learning/tests/test_ledger_and_report.py` | 5.0 KB |
| `learning-beyond-gradients-main/heuristic_learning/tests/test_policies.py` | 2.8 KB |
| `learning-beyond-gradients-main/heuristic_learning/tests/test_rl_baseline.py` | 0.5 KB |
| `learning-beyond-gradients-main/heuristic_learning/tests/test_search.py` | 0.7 KB |
| `learning-beyond-gradients-main/ig_0c2dd0d2f07176560169faa8a1edd081968d1579bca5cba35f.png` | 833.1 KB |
| `learning-beyond-gradients-main/ig_0c2dd0d2f07176560169fab20d5a708196b02a2dd41def1241.png` | 818.2 KB |
| `learning-beyond-gradients-main/ig_0c2dd0d2f07176560169fbc256930481969d3c6ba3316d5486.png` | 818.3 KB |
| `learning-beyond-gradients-main/learning-beyond-gradient.en.md` | 48.3 KB |
| `learning-beyond-gradients-main/learning-beyond-gradient.html` | 156.8 KB |
| `learning-beyond-gradients-main/learning-beyond-gradient.md` | 44.5 KB |
| `learning-beyond-gradients-main/mujoco/ant/ant_envpool.xml` | 5.4 KB |
| `learning-beyond-gradients-main/mujoco/ant/heuristic_ant.py` | 40.6 KB |
| `learning-beyond-gradients-main/mujoco/ant/heuristic_ant_min_policy.py` | 10.1 KB |
| `learning-beyond-gradients-main/mujoco/ant/heuristic_ant_mpc_default_6146_render480.mp4` | 1.33 MB |
| `learning-beyond-gradients-main/mujoco/ant/heuristic_ant_sample_efficiency.png` | 124.9 KB |
| `learning-beyond-gradients-main/mujoco/ant/heuristic_ant_trials.jsonl` | 67.6 KB |
| `learning-beyond-gradients-main/mujoco/ant/heuristic_ant_trials_summary.csv` | 10.6 KB |
| `learning-beyond-gradients-main/mujoco/halfcheetah/heuristic_halfcheetah_sample_efficiency.png` | 91.4 KB |
| `learning-beyond-gradients-main/mujoco/halfcheetah/heuristic_halfcheetah_v5.py` | 32.5 KB |
| `learning-beyond-gradients-main/mujoco/halfcheetah/heuristic_halfcheetah_v5_log.md` | 47.7 KB |
| `learning-beyond-gradients-main/render_learning_beyond_gradient.py` | 7.7 KB |
| `learning-beyond-gradients-main/requirements.txt` | 0.0 KB |
| `learning-beyond-gradients-main/site/comments.css` | 4.9 KB |
| `learning-beyond-gradients-main/site/comments.js` | 9.8 KB |
| `learning-beyond-gradients-main/site/template.html` | 30.9 KB |
| `learning-beyond-gradients-main/vizdoom/README.md` | 1.8 KB |
| `learning-beyond-gradients-main/vizdoom/d1_cv_10seed_render_35fps.mp4` | 5.79 MB |
| `learning-beyond-gradients-main/vizdoom/d3_cv_best_10seed_render_35fps.mp4` | 11.66 MB |
| `learning-beyond-gradients-main/vizdoom/heuristic_vizdoom_d1_cv.py` | 7.4 KB |
| `learning-beyond-gradients-main/vizdoom/heuristic_vizdoom_d3_cv.py` | 40.5 KB |
| `learning-beyond-gradients-main/vizdoom/record_vizdoom_d3_cv.py` | 4.4 KB |
| `不训练神经网路也能打出理论最高分：Heuristic Learning 的设计逻辑｜ 一定要配温开水 (2026_12_27 15：26：42).html` | 940.2 KB |

---

## 七、与本项目（EdgeIntelligenceAnythingPy）的关联

- **可解释策略资产**：本项目侧重视觉/工业检测与边缘部署，主链路仍是神经网络；HL 的「代码即策略 + 显式状态表示 + 回归测试」思路，可作为规则型后处理、异常判定兜底、设备控制/回放诊断的设计参考。
- **审计式迭代机制**：`trials.jsonl` 追加账本、dev/holdout/audit 三段 seed、失败分析必填项，适合移植到模型训练与缺陷检测参数调优的实验管理中，避免「只在最好 seed 上汇报」。
- **System 1 / System 2 分工**：浅层 NN 负责感知、显式 Heuristic System 负责线上决策与安全边界、coding agent 周期性分析失败并更新代码，与边缘端「轻量推理 + 可审计规则」的部署约束高度契合。
- **参考边界**：本目录仅作只读参考，不参与 EdgeIntelligenceStudio 运行时与打包；对应索引条目已登记在 `reference/REFERENCE.md`。
