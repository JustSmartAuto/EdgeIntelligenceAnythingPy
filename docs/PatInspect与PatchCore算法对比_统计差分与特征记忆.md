# PatInspect 与 PatchCore 算法对比：统计像素差分 vs 特征记忆库

> 探索对象：`C:\Users\Lenovo\Downloads\项目源码\统计方式图像差分_2603121743`
> 对比对象：本仓库 `reference/patchcore-tfjs` 与 `TrainingWeb/patchcore`
> 补充对象：`D:\JustStupid\diffimg图像差分检测_2603170732` 的 odiff 差分统计
> 结论先行：三者不是替代关系。PatInspect 用“逐像素统计基线 + 绝对差分”回答“哪里和标准图不一样”；PatchCore 用“预训练特征 + 正常 patch 记忆库”回答“哪里不像见过的正常纹理”；odiff 用“YIQ 感知色差 + 全局阈值”回答“两张图有多少像素肉眼可见地不同”。PatInspect 快、轻、可解释，但对配准和光照极敏感；PatchCore 对自然变化和未知缺陷更稳，但需要更多算力与阈值标定；odiff 最快、最确定，适合截图/渲染回归，不适合容忍生产波动。

---

## 1. 资料来源与复现实验

### 1.1 PatInspect 侧

- 源码：`统计方式图像差分_2603121743/src/main/java/com/patinpect/`，共 7 234 行 Java（桌面 Swing + J2ME 双端）。
- 原理：`PatInpect原理简介.pdf`，4 页 Cognex VisionPro `PatInspect Theory` 文档。
- 界面与素材：4 张完整界面截图、2 张车辆合格证局部图、6 张 52×73 左右的曲线字符测试图。
- 核心类：
  - `core/PatInspectAnalyzer.java`：规范化、原始差异、阈值差异、统计。
  - `core/TrainedPattern.java`：均值模式、标准差图、阈值图、Sobel 伪标准差。
  - `core/PatInspectController.java`：单图/统计训练流程、输出图与缺陷图。
  - `io/OutputImage.java`：黑底白缺陷图、亮/暗差异图。

### 1.2 PatchCore 侧

- 算法论文：Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, arXiv:2106.08265。
- 本地实现：`reference/patchcore-tfjs`（Wide-ResNet50-2 / tiny 主干、3×3 patch、coreset、最近邻、热图与 AUROC）。
- 产品化入口：`TrainingWeb/patchcore/`，已合并到训练页的「PatchCore 无监督异常检测」卡片。
- 参考图：`docs/images/paper_fig_02.png` 为 PatchCore 原论文架构图，`paper_fig_01.png` 为 MVTec 异常定位示例。

### 1.3 odiff 侧

- 工程：`diffimg图像差分检测_2603170732`，Python Tk 三栏界面（Base / Compare / Diff）+ `odiff-windows-x64.exe`。
- 引擎：`odiff-main/`，Zig 实现，SIMD（SSE2 / AVX2 / AVX512 / NEON / RVV），原为 OCaml `Diff.ml` 的移植。
- 统计接口：`--parsable-stdout` 输出 `diffCount;diffPercentage`，退出码 `0=一致`、`22=像素差异`、`21=布局差异`；Python 封装解析为 `DiffResult`。
- 默认参数：`threshold=0.1`、差异色 `#ff0000`、可选 `--aa` 忽略抗锯齿、`--diff-mask` 透明底、`--diff-overlay` 白底叠加、`--ignore` 忽略区域。
- 参考文档：项目 README 已给出 PatInspect vs odiff 的定性对照，本文补充**逐像素统计公式、实测差分计数与三方对比**。

### 1.4 本文的复现实验

为了在**同一份数据**上观察三种机制，本文构造了一组合成样本：

- 12 张 128×128 正常图：同一几何图案，叠加 ±12% 全局亮度、σ=2.2 的高斯噪声、轻微正弦亮度梯度。
- 1 张缺陷图：在正常图上加入 26×2 的暗划痕、6×6 的亮斑、并抹掉一段文字线。
- PatInspect：12 张统计训练，阈值 `A=1, B=10`（`B=0` 的结果也保留用于说明噪声敏感性）。
- PatchCore：同一批 12 张训练，tiny 主干、128×128 输入、3×3 patch、20% approx-greedy coreset，得到 614×128 的 memory bank。
- odiff：无训练，分别以“正常参考图”和“PatInspect 平均模式图”为 Base，与正常/缺陷图比较；阈值取 0.05 / 0.1 / 0.2，记录 `diffCount` 与 `diffPercentage`。

> 说明：PatchCore 这里用 tiny 随机主干，只为验证机制与定位趋势，不代表工业精度；真实产线应使用 ImageNet Wide-ResNet50-2 与更多正常样本。odiff 的百分比是“差异像素 / 两图最大外接矩形面积”，与 PatInspect 的“缺陷像素 / 重叠区域面积”并非严格同一分母。

![PatInspect 与 PatchCore 同样本输出对比](assets/patinspect-vs-patchcore/comparison_montage.png)

*图 1：同一合成缺陷样本上的输出对比。上排为 PatInspect 的平均模式、标准差图、阈值图；下排为原始差异、阈值差异、软件的黑白缺陷图，以及 PatchCore 的异常热图。*

---

## 2. PatInspect 算法拆解

### 2.1 定位：像素级“标准答案”比对

PatInspect 是 Cognex VisionPro 的经典缺陷检测工具。它先在一组**无缺陷**训练图上建立“标准模式”，运行时把输入图与标准模式逐像素比较，输出一张突出差异的图像。它不学习“缺陷长什么样”，只学习“正常长什么样”。

它有一个重要前提：**自身不做区域配准**。Cognex 文档明确要求先用 PMAlign/PatMax 定位物体，把 Pose 传给 PatInspect，否则工件位置、旋转、缩放变化会被当成缺陷。

### 2.2 训练：均值模式、标准差图、阈值图

设第 `N` 张训练图为 `I_N`，当前均值为 `Mean_{N-1}`，则：

```text
Mean_N = ((N - 1) * Mean_{N-1} + I_N) / N
```

逐像素标准差：

```text
Std(x, y) = sqrt( (1/N) * Σ_i (I_i(x,y) - Mean(x,y))^2 )
```

阈值图：

```text
Threshold(x, y) = A * Std(x, y) + B
```

- `A`：阈值比例，放大/缩小“正常波动”的容忍度。
- `B`：阈值偏移，整体抬高/降低判定门槛。
- 单张训练图时没有真实标准差，代码用 **Sobel 边缘幅值**生成“伪标准差图”：边缘处阈值高、平坦处阈值低，减少边缘误报。Sobel 的 `scale/offset` 只在单图模式生效。

### 2.3 推理：规范化 → 绝对差 → 阈值差 → 缺陷图

```text
RawDiff(x, y)     = |NormalizedInput(x, y) - Mean(x, y)|
Thresholded(x, y) = RawDiff > Threshold ? max(0, RawDiff - Offset) : 0
DefectMap(x, y)   = Thresholded > AvgThreshold ? 255 : 0
```

其中 `Offset` 在单图模式取 Sobel offset，在统计训练模式取 Threshold offset。`AvgThreshold` 是阈值图的全局均值，用于把灰度差异二值化成“黑底白缺陷”。

PatInspect 提供 7 种规范化，用于在比对前把输入图的整体亮度/对比度拉回训练模式：

| 规范化 | 作用 | 适用场景 | 局限 |
| --- | --- | --- | --- |
| Identity | 不做任何处理 | 设计调试、光照绝对稳定 | 对亮度变化零容忍 |
| Histogram Equalization | 让输入与模式的直方图匹配 | 小缺陷、轻微光照变化 | 大缺陷会污染直方图 |
| Mean and Standard Deviation | 匹配均值与标准差 | 中等缺陷、较大光照变化 | 对局部光照不均无效 |
| Match Tails | 匹配直方图两端尾部 | 强眩光、阴影 | 尾部估计不稳定 |
| Robust Line Fit | 稳健拟合直方图映射 | 缺陷面积 ≥25%、处理时间可接受 | 计算更慢 |
| Local Correction | 分块匹配均值/标准差 | 图像存在亮度梯度 | 块大小需调，块边界可能突变 |
| Enhanced Local Correction | 更强的局部分块校正 | 复杂光照 | 更慢 |

> 本仓库的 Java 实现里，`MATCH_TAILS` 与 `ROBUST_LINE_FIT` 被简化为直方图均衡/均值方差；`InterpolationMode` 目前只保存、不参与分析；`TrainingRegion` 的仿射区域也只存在于 UI/数据结构，分析器实际对整图逐像素比较；`savePattern()`/`loadPattern()` 仍是 TODO，重启程序需要重新训练。因此它是“PatInspect 原理复刻”，不是 VisionPro 的完整工程实现。

### 2.4 工程输出

![PatInspect 训练参数界面](assets/patinspect-vs-patchcore/ui_training_params.png)

*图 2：训练参数页。左侧是已训练模式图与统计训练计数，右侧是 Sobel 缩放/偏移、阈值比例/偏移、插值法，以及“抓取训练图像与原点 / 训练新模式 / 统计训练当前模式 / 结束统计训练”。*

![PatInspect 运行参数界面](assets/patinspect-vs-patchcore/ui_runtime_params.png)

*图 3：运行参数页。规范化默认 `HistogramEqualization`，可分别生成非规范化/规范化匹配图、绝对/较亮/较暗差异图。*

![PatInspect 图形显示界面](assets/patinspect-vs-patchcore/ui_graphics.png)

*图 4：图形页控制显示模式图、阈值图、匹配图、差异图、缺陷图、原点/区域/掩模等叠加层。*

![PatInspect 训练区域与原点](assets/patinspect-vs-patchcore/ui_training_region.png)

*图 5：训练区域与原点页。支持仿射矩形/圆/椭圆/多边形/线段、仿射/透视/无变换、原点选择与 X/Y/边长/旋转/倾斜/缩放/纵横比等参数。*

实际运行时，输出图包括：模式图、标准差图、阈值图、规范化图、原始差异、阈值差异、黑底白缺陷图、较亮差异、较暗差异。图 1 展示了其中最关键的一组。

### 2.5 一个真实使用场景

项目自带的两张截图是车辆合格证上半部分对比：训练区为合格证表格区域，运行参数用直方图均衡化，目标是发现打印缺失、错位、脏污等外观缺陷。

![车辆合格证上半部分](assets/patinspect-vs-patchcore/certificate_top.png)

*图 6：车辆合格证局部，适合“固定工位 + 固定姿态 + 打印/表格缺陷”的 PatInspect 场景。*

项目还附带 6 张 52×73 左右的曲线字符图：

![6 张真实测试小图](assets/patinspect-vs-patchcore/test_strip.png)

*图 7：6 张曲线字符测试图。尺寸并不完全一致（52×73、55×76、57×79 等），直接统计训练会因尺寸不同越界；必须先裁剪/配准到同一尺寸。*

这组小图也暴露了 PatInspect 的工程边界：**它默认所有输入与训练图逐像素对齐且同尺寸**。本文在复现时先做了中心裁剪，否则 `TrainedPattern.calculateNewMean()` 会直接抛出 `ArrayIndexOutOfBoundsException`。

---

## 3. PatchCore 算法拆解

### 3.1 定位：正常 patch 的“记忆库”

PatchCore 是无监督异常检测：训练阶段只用正常图，把正常图像的**局部特征**存进 memory bank；推理阶段把测试图的每个 patch 与 memory bank 做最近邻搜索，距离越大越异常。

![PatchCore 论文架构](images/paper_fig_02.png)

*图 8：PatchCore 原论文架构：预训练编码器提取局部 patch 特征，coreset 子采样构建 memory bank，测试时做最近邻搜索并生成异常分数与分割图。*

### 3.2 建库流程

1. 每张正常图做 `Resize(256) → CenterCrop(224) → ImageNet Normalize`。
2. Wide-ResNet50-2 取 `layer2`（stride 8）与 `layer3`（stride 16）特征。
3. 每层做 3×3 unfold（padding 1），得到 `C×3×3` 的局部 patch 向量；`layer3` 的 patch 网格双线性对齐到 `layer2`。
4. 两层 patch 向量分别自适应池化到 1024 维，拼接后再池化到 1024 维。
5. 对所有正常 patch 做近似贪心 coreset（默认 10%，投影 128 维），得到 memory bank。

```text
Bank = Coreset( { f(I_i, p) | I_i ∈ 正常训练集, p ∈ patch } )
```

### 3.3 推理流程

```text
s(p)      = min_{m ∈ Bank} || f(I, p) - m ||_2^2
Score_img = max_p s(p)
Map       = GaussianBlur( BilinearUpsample( reshape(s(p)) ), σ=4 )
```

- 图像分数取所有 patch 分数的最大值，保证“只要有一个局部异常就报警”。
- patch 分数还原成 `h×w` 后双线性放大到输入尺寸，再高斯平滑，得到热图。
- 阈值不是算法自带的，需要在验证集上按 AUROC/最佳 F1 标定。

### 3.4 本仓库实现

`reference/patchcore-tfjs` 与 PyTorch 原工程逐阶段对齐（tiny 主干、64×64）：

| 阶段 | max\|Δ\| |
| --- | ---: |
| 预处理 | `2.4e-7` |
| layer2 特征 | `7.5e-8` |
| layer3 特征 | `3.9e-8` |
| patch 特征 | `7.7e-7` |
| patch 分数 | `5.5e-7` |
| 图像分数 | `4.5e-7` |
| 异常图 | `3.4e-7` |

`TrainingWeb/patchcore/` 进一步把建库、检测、AUROC 评估、原图尺寸训练、Grid 动画 AVIF 逐帧检测封装成浏览器工具，WebGL 即可运行。

---

## 4. odiff 差分统计拆解

<img src="assets/patinspect-vs-patchcore/odiff-icon.png" width="88" align="right" alt="odiff">

### 4.1 定位：两张图的确定性像素回归

odiff 不训练模型，也不维护“标准图”：它直接比较 **Base** 与 **Compare** 两张图，输出差异像素数、差异百分比和一张高亮差异的结果图。它的设计目标是截图、渲染结果、文档、AI 生成图等“应当像素级一致”的场景，而不是容忍来料与光照波动的产线缺陷检测。

项目 `diffimg图像差分检测_2603170732` 在 odiff 外封装了 Python Tk 三栏界面：左侧 Base、中间 Compare、右侧 Diff，支持拖拽、缩放、自动保存，并把 CLI 的 `count;percentage` 解析成界面上的 `DiffResult`。

### 4.2 逐像素色差：YIQ 加权平方差

odiff 不直接比较 RGB，而是先转 YIQ（NTSC 传输色彩空间），再用人眼敏感度加权：

```text
Y = 0.29889531·R + 0.58662247·G + 0.11448223·B
I = 0.59597799·R - 0.27417610·G - 0.32180189·B
Q = 0.21147017·R - 0.52261711·G + 0.31114694·B

Δ = 0.5053·(Y₁-Y₂)² + 0.299·(I₁-I₂)² + 0.1957·(Q₁-Q₂)²
```

半透明像素先按白底混合：

```text
C' = 255 + (C - 255) · α/255
```

阈值不是直接作用在 `Δ` 上，而是换算成 YIQ 最大可能色差的平方比例：

```text
max_delta = 35215 × threshold²
差异像素 ⇔ Δ > max_delta
```

| `threshold` | `max_delta` | 直观含义 |
| ---: | ---: | --- |
| 0.05 | 88.04 | 很灵敏，微小色差即报警 |
| 0.10 | 352.15 | 默认值，平衡灵敏度与噪声 |
| 0.20 | 1408.60 | 只报明显色差 |

### 4.3 抗锯齿与忽略区域

- `--aa`：对每个差异像素检查 3×3 邻域。若最暗/最亮兄弟像素在两张图中都有 ≥3 个同色邻居，则判为抗锯齿并忽略，避免字体/矢量边缘因亚像素渲染产生误报。
- `--ignore x1:y1-x2:y2,...`：把忽略区域按行展开成像素区间，在计数与着色前跳过。
- `--diff-mask`：只输出变更像素，背景透明；`--diff-overlay 0.5`：在原图上加白色蒙版，便于人眼阅读；默认输出是“Base 图 + 差异像素染成 `--diff-color`”。

### 4.4 统计口径

```text
diffCount      = 超过 max_delta 且未被抗锯齿/忽略区域排除的像素数
diffPercentage = 100 × diffCount / (max(width₁,width₂) × max(height₁,height₂))
```

- 退出码：`0` 完全一致，`22` 存在像素差异，`21` 布局差异（配合 `--fail-on-layout`）。
- `--parsable-stdout` 输出 `diffCount;diffPercentage`，例如 `134;0.82`。
- 尺寸不同时按重叠区域逐像素比较，较大图多出来的**非透明**像素直接计入差异，不参与颜色阈值判断。
- `diffPercentage` 的分母是两图最大外接矩形，不是重叠面积，因此尺寸差异会直接稀释/放大百分比。

### 4.5 同样本差分统计

以 128×128 合成样本为例，分别用“正常参考图”和“PatInspect 平均模式图”作为 Base：

| Base | Compare | `t=0.05` | `t=0.1`（默认） | `t=0.2` |
| --- | --- | ---: | ---: | ---: |
| 正常图 | 正常图 | 0；0.00% | 0；0.00% | 0；0.00% |
| 正常图 | 缺陷图 | 146；0.89% | 134；0.82% | 116；0.71% |
| 平均模式 | 正常图 | 3；0.02% | 0；0.00% | 0；0.00% |
| 平均模式 | 缺陷图 | 137；0.84% | 134；0.82% | 116；0.71% |

![odiff 差异图](assets/patinspect-vs-patchcore/odiff_diff.png)

*odiff 默认输出：Base 图上把超过阈值的像素染红。暗划痕、缺失文字线、亮斑都被标出；这与 PatInspect 在 `B=10` 时漏掉暗划痕形成对比。*

![三种方法输出对比](assets/patinspect-vs-patchcore/tri_method_comparison.png)

*同一缺陷样本：PatInspect 黑白缺陷图、odiff 红字差异图、PatchCore 热图。三者都定位到亮斑与缺线；odiff 额外标出暗划痕，而 PatInspect 因阈值偏移将其抑制。*

### 4.6 工程注意

- **无归一化、无训练**：Base/Compare 必须同设备、同参数、同渲染条件采集；光照变化会被当成差异。
- **无几何配准**：尺寸不同只比较重叠区域，位移/旋转/缩放会产生大量边缘差异。
- **BMP 兼容**：odiff 只认 24/32 位、BI_RGB/BI_BITFIELDS 的 BMP；8 位灰度/RLE BMP 会被封装层先用 Pillow 转 PNG。
- **中文路径**：Windows 下 odiff 以 ANSI 代码页解析参数，项目封装会把输入暂存到纯 ASCII 临时目录，再以相对路径调用。
- **速度**：128×128 小图含进程启动约 35 ms；核心 SIMD 差分在大图上仍是毫秒级，但每次调用都有进程/解码开销。长期运行可用 odiff 的 server 模式避免反复 fork。
- **统计是“像素数”而非“缺陷数”**：odiff 不做 Blob 聚类，一个 100 像素的缺陷和一个 100 个 1 像素的噪点，`diffCount` 可能相同。

---

## 5. 三方并排对比

| 维度 | PatInspect | PatchCore | odiff |
| --- | --- | --- | --- |
| 核心思想 | 逐像素统计基线 + 绝对差分 | 预训练局部特征 + 正常 patch 最近邻 | 两张图直接做 YIQ 感知色差 + 全局阈值 |
| 训练数据 | 少量正常图；单图也可（Sobel 伪标准差） | 较多正常图；需要覆盖正常变化 | 无训练，只需一张 Base |
| 是否需要缺陷样本 | 不需要 | 不需要 | 不需要 |
| 训练产物 | 均值图 + 标准差图 + 阈值图 | memory bank（coreset 后的特征矩阵） | 无 |
| 训练成本 | 毫秒到秒级，纯算术 | 特征提取 + coreset，分钟级 | 0 |
| 推理复杂度 | `O(H×W)`，逐像素 | `O(P×M×D)`，patch × bank × 维度 | `O(H×W)`，SIMD 加速 |
| 内存占用 | 2~3 张 8 位灰度图 | 几十 KB 到几十 MB，取决于样本数与 coreset | 2 张解码图 + 输出图 |
| 配准要求 | **极高**，必须 PMAlign/固定工位 | 中等，局部特征可容忍小形变，但仍需大致对齐 | **极高**，要求同尺寸、像素级对齐 |
| 光照鲁棒性 | 依赖规范化；无规范化时极敏感 | 较强，ImageNet 特征对亮度变化更稳 | 无归一化，极敏感 |
| 小缺陷/低对比度 | 强，逐像素可捕获细微灰度差 | 受下采样与 patch 尺寸限制，可能漏检 | 强，阈值可低到 0.005，但噪声同样敏感 |
| 大缺陷/未知形状 | 可检测，但大缺陷会污染统计/规范化 | 强，不依赖缺陷形状先验 | 可检测并计数，但无“学习”能力 |
| 纹理/结构异常 | 依赖阈值与规范化，边缘易误报 | 强，局部纹理建模更自然 | 可检测像素级差异，边缘/抗锯齿需 `--aa` |
| 逻辑/语义异常 | 基本无能为力 | 也容易漏检（特征仍偏外观） | 无能为力 |
| 输出 | 原始差异、阈值差异、黑白缺陷图、亮/暗差异 | 图像分数、patch 热图、异常分割 | `diffCount`、`diffPercentage`、红字差异图/透明掩码/白底叠加 |
| 可解释性 | 很高：每个像素的绝对差与亮暗方向 | 中等：热图 + 可回溯最近正常 patch | 很高：每个差异像素与百分比一一对应 |
| 阈值 | `A/B` + 规范化，物理意义清晰 | 需验证集标定，无内在阈值 | 全局标量 `0~1`，`maxDelta=35215·t²` |
| 增量训练 | 运行均值可在线更新 | 重新提特征/重建 bank 更常见 | 无训练，换 Base 即换标准 |
| 部署 | Java/CPU/嵌入式，轻量 | TFJS/WebGPU/ONNX，依赖预训练主干 | 单 EXE，Zig SIMD，毫秒级 |
| 典型场景 | 印刷、标签、表格、字符、固定工位外观 | 纹理、划痕、脏污、装配异常、未知缺陷 | 截图、渲染、文档、视觉回归等确定性像素比较 |

### 5.1 最关键的差异

**PatInspect 建模的是“像素值”，PatchCore 建模的是“局部特征分布”，odiff 则不做建模。**

- PatInspect 的差异是**有符号、可分解**的：可以分别输出“比标准亮”和“比标准暗”，这对判断缺陷极性（凸起/凹陷、漏印/多印）非常有用。
- PatchCore 的距离是**无符号的异常程度**：它告诉你“这里不像正常”，但不直接告诉你“这里是亮还是暗、多了还是少了”。
- odiff 的差异是**成对、确定、可计数**的：给定 Base/Compare 与阈值，`diffCount` 与 `diffPercentage` 完全可复现；但它没有“正常波动”的概念，Base 之外的一切变化都算差异。
- PatInspect 的误报通常来自**配准误差、光照变化、正常波动超过阈值**；PatchCore 的误报通常来自**罕见但正常的纹理、背景变化、主干域偏移**；odiff 的误报通常来自**采集噪声、压缩伪影、字体抗锯齿、1 像素位移**。
- PatInspect 对“标准图里没有出现过的新正常样式”几乎零容忍；PatchCore 因为特征空间更平滑，对少量新样式更宽容，但也可能把真实缺陷当成“见过的纹理”；odiff 则完全不接受新样式。

### 5.2 为什么 PatInspect 必须配准

PatInspect 的比较是 `|Input(x,y) - Mean(x,y)|`。工件平移 1 像素，边缘两侧就会产生巨大的绝对差；旋转/缩放更是灾难。Cognex 文档因此明确要求 PMAlign/PatMax 先把物体定位到训练时的 Pose，再让 PatInspect 在正确区域比对。

PatchCore 也不是完全不怕位移，但它的 patch 特征经过 8/16 倍下采样与 3×3 聚合，对 1~2 像素的抖动、轻微形变更宽容；当然，大幅旋转/缩放仍需要配准或数据增强。odiff 与 PatInspect 一样对位移零容忍，但连“统计正常波动”的缓冲都没有，1 像素位移会直接变成一条边缘差异。

---

## 6. 同数据实测：一个缺陷，三种看法

### 6.1 实验设置

- 数据：12 张 128×128 合成正常图 + 1 张含暗划痕/亮斑/缺线的缺陷图。
- PatInspect：统计训练 12 张，`HistogramEqualization` 之外先用 `Identity` 观察纯差分；阈值 `A=1`。
  - `B=0`：完全按 `1×Std` 判定。
  - `B=10`：整体抬高 10 个灰度级，抑制噪声。
- PatchCore：tiny 主干、128×128、3×3 patch、20% coreset，614×128 bank。

### 6.2 结果

| 指标 | PatInspect `B=0` | PatInspect `B=10` | PatchCore（tiny） | odiff `t=0.1` |
| --- | ---: | ---: | ---: | ---: |
| 正常图差异 | 312 像素（1.90%） | 15 像素（0.092%） | 图像分数 0.009653 | 0 像素（0.00%） |
| 缺陷图差异 | 477 像素（2.91%） | 149 像素（0.909%） | 图像分数 0.129410 | 134 像素（0.82%） |
| 最大值 | 180 | 170 | patch 最大距离 0.069055 | 134（计数） |
| 判定分离度 | 1.53×（像素比） | 9.9×（像素比） | 13.4×（图像分数） | ∞（0→134） |
| 推理耗时 | 毫秒级 | 毫秒级 | 2.9~3.8 s（Node 纯 JS，tiny） | 约 35 ms（含进程启动） |

> odiff 一列以 PatInspect 平均模式图为 Base、正常/缺陷图为 Compare；其分母为 128×128，Baseline 与 Compare 均为 8 位灰度。PatInspect 与 PatchCore 的分母/分数含义不同，表中仅作量级与趋势对照，不做严格精度排名。

![PatInspect 缺陷叠加](assets/patinspect-vs-patchcore/patinspect_defect_overlay.png)

*图 9：把 PatInspect 黑白缺陷图叠加回缺陷样本。亮斑与缺失的文字线被稳定检出；低对比度暗划痕未超过阈值，被漏掉。*

![PatchCore 正常样本热图](assets/patinspect-vs-patchcore/patchcore_normal.png)

*图 10：同一模型对正常样本的热图，整体接近冷色，仅边缘有轻微响应。*

### 6.3 观察

1. **PatInspect 的默认 `B=0` 噪声误报明显**：12 张正常图的亮度/噪声波动使 1.9% 像素超过 `1×Std`。把 `B` 调到 10 后降到 0.09%，但暗划痕也被一起抑制。这说明 PatInspect 的 `A/B` 不是“越灵敏越好”，而是灵敏度与误报的直接权衡。
2. **PatInspect 对“亮斑/缺线”非常敏感且定位精确**：黑白缺陷图的像素位置与缺陷几乎一一对应，且能区分亮/暗方向。
3. **PatchCore 的分数分离更干净**：正常 0.0097、缺陷 0.1294，约 13.4 倍，无需逐像素调阈值；但 tiny 主干 + 128 输入导致热图只有 16×16 网格，定位是“块级”的，亮斑中心与热图峰值有偏差。
4. **三者漏检的点不同**：PatInspect 漏掉低对比度暗划痕；PatchCore 对细划痕的响应也被 patch 下采样平滑掉，热图主要响应亮斑与缺线区域；odiff 在默认 `t=0.1` 下把暗划痕、缺线、亮斑都标了出来，因为它对“成对像素差”最直接，不需要跨图统计。
5. **odiff 的“零误报”是条件性的**：正常图与正常图比较为 0，但这是在同一张图/同一采集条件下；一旦有 1 像素位移、压缩噪声或光照变化，`diffCount` 会迅速上升。它的价值在于**确定性回归**，不在于容忍生产波动。
6. **工业上常见的做法不是三选一**：PatInspect 负责高灵敏像素差分与亮/暗极性，PatchCore 负责纹理/未知缺陷与热图复核，odiff 负责离线样本、渲染结果和 Golden Sample 的确定性回归与统计留档。

---

## 7. 工程选型建议

### 7.1 优先选 PatInspect

- 工位固定、工件姿态稳定，或已有 PMAlign/模板定位。
- 缺陷主要表现为**亮度差、缺印、多印、错位、脏污、字符缺失**。
- 需要极低算力、低内存、确定性毫秒级响应。
- 需要向产线/客户解释“这里比标准亮/暗多少”，要可追溯的像素级证据。
- 训练样本很少，甚至只有一张标准图（此时依赖 Sobel 伪标准差，需谨慎）。

### 7.2 优先选 odiff

- 比较对象是**应当逐像素一致**的两张图：截图、渲染结果、文档、海报、AI 生成图、Golden Sample 回归。
- 需要**确定、可复现、可留档**的差异像素数与百分比，而不是“异常分数”。
- 需要 CI/批处理里快速判断“有没有变”，并用红字图/透明掩码直接定位。
- 输入已严格对齐、同尺寸、同设备、同渲染参数；能接受无归一化、无配准。

### 7.3 优先选 PatchCore

- 工件存在允许的自然纹理变化、光照变化、轻微形变。
- 缺陷形状未知、样本稀少，无法枚举缺陷类型。
- 需要“异常热图”做二次复核或人工确认。
- 有 GPU/WebGPU 或可接受 CPU 秒级推理。
- 有验证集可标定图像级阈值（AUROC/最佳 F1）。

### 7.4 混合方案

1. **粗筛 + 复核**：PatInspect 先以较高灵敏度跑一遍，把差异像素/区域送给 PatchCore 或人工复核，降低 PatchCore 的调用频率。
2. **极性 + 语义**：PatInspect 的亮/暗差异图给出缺陷极性，PatchCore 热图给出“是否像正常纹理”，两者互补。
3. **Golden Sample 回归**：odiff 负责离线/换型/渲染回归的确定性差分与统计留档；PatInspect/PatchCore 负责在线、容忍波动的缺陷检测。
4. **共享配准**：无论用哪种，都先用 PMAlign/特征匹配把输入对齐到训练 Pose；PatInspect 与 odiff 对配准误差的惩罚远大于 PatchCore。
5. **阈值分层**：PatInspect 用 `A/B` 控制像素级灵敏度；PatchCore 用验证集控制图像级报警阈值；odiff 用 `t` 控制“肉眼可见色差”的全局门槛；不要让一个阈值承担三种职责。

### 7.5 与本仓库的关系

- PatchCore 已产品化在训练页：`TrainingWeb/patchcore/`，支持正常样本建库、原图尺寸训练、逐帧检测、AUROC 评估与热图。
- SAM3 已产品化在标注页：`static/sam3.html` + `sam3_service.py`，用于提示式分割与多边形标注。
- PatInspect 目前是独立 Java 参考工程，尚未接入主工作台。若要接入，建议作为训练页的「统计差分基线」工具：服务端用 NumPy/Pillow 复刻均值/标准差/阈值/差分，前端复用训练页的图片与数据集选择；同时把 PMAlign/配准作为前置步骤，而不是假设输入已经对齐。
- odiff 目前是独立 Python + Zig 工程，也未接入主工作台。它适合作为「Golden Sample 回归/数据集一致性检查」工具：对同一批次图片与基准图做 `diffCount/diffPercentage` 留档，或对训练/测试集做重复图、版本漂移检查。

---

## 8. 结论

1. **PatInspect 是“标准答案比对”，PatchCore 是“正常纹理记忆”，odiff 是“成对像素回归”。** 前者依赖配准与光照稳定，后者依赖正常样本覆盖与预训练特征，odiff 依赖两张图严格同源、同尺寸、同采集条件。
2. **PatInspect 的优势在速度、内存、可解释性和亮/暗极性**；劣势在配准敏感、阈值需手调、对未知外观变化零容忍。
3. **PatchCore 的优势在未知缺陷、自然变化和热图定位**；劣势在算力、阈值标定、定位粒度与逻辑异常漏检。
4. **odiff 的优势在确定性、极简、`diffCount/diffPercentage` 可直接留档**；劣势在无归一化、无配准、无“正常波动”概念，任何采集变化都会变成差异。
5. **在本项目的固定工位证书/表格/印刷类场景，PatInspect 是非常强的在线基线**；如果现场存在姿态抖动、纹理变化或缺陷类型不可枚举，PatchCore 更合适；如果只是比较两张应当一致的图或做 Golden Sample 回归，odiff 最简单直接。三者组合通常比单用任何一种更稳。
6. 本次复现也说明：**算法对比不能只看论文指标，必须看工程约束**——同尺寸、同姿态、同光照、阈值标定、内存与推理时间，往往比算法名字更决定成败。

---

## 9. 附录：复现命令与参数

### 9.1 PatInspect 侧

- 源码编译：`javac -encoding UTF-8 -sourcepath src/main/java ...`
- 统计训练：`TrainedPattern.addTrainingImage()` 逐张累加，`generateStdDevImage()`、`setThresholdOffset()`、`generateThresholdImage()`。
- 推理：`PatInspectAnalyzer.setNormalizationMethod(IDENTITY)`，`analyze(image)`。
- 缺陷图：`OutputImage.generateDefectMap(thresholdedDiff, avgThreshold)`。
- 关键默认值：`thresholdScale=1.0`、`thresholdOffset=0.0`、`sobelScale=1.0`、`sobelOffset=0.0`、`localCorrection=32×32`、`normalization=HISTOGRAM_EQUALIZATION`。

### 9.2 PatchCore 侧

```bash
# 建库（tiny 主干，合成数据）
node train.js --data <mvtec-root> --class synthetic --backbone tiny \
  --resize 128 --imagesize 128 --pretrain-dim 128 --target-dim 128 \
  --coreset 0.2 --sampler approx_greedy --out <model-dir>

# 单图推理
node predict.js --model <model-dir> --image <defect.png> --out <heatmap.png>
```

- 本次运行：3 072 个 patch → 614×128 bank；建库约 13.8 s（特征提取 9.1 s、coreset 4.7 s）；推理 2.9~3.8 s（Node 纯 JS）。
- 真实部署建议：Wide-ResNet50-2 + ImageNet 权重 + 224×224 输入 + 10% coreset，并在验证集上标定图像级阈值。

### 9.3 odiff 侧

```bash
# 基本差分：输出 diffCount;diffPercentage
odiff-windows-x64.exe base.png compare.png diff.png -t 0.1 --parsable-stdout

# 忽略抗锯齿、输出透明掩码、忽略指定区域
odiff-windows-x64.exe base.png compare.png mask.png -t 0.1 --aa --diff-mask \
  --ignore 0:0-100:40,200:300-260:360 --parsable-stdout
```

- 本次运行：128×128 灰度图，`t=0.1` 得 `134;0.82`；`t=0.05` 得 `146;0.89`；`t=0.2` 得 `116;0.71`。
- 正常图 vs 正常图：`0;0.00`；平均模式 vs 正常图：`0;0.00`；平均模式 vs 缺陷图：`134;0.82`。
- 耗时：含进程启动约 35 ms（20 次中位数）；长期批处理建议复用 server 模式。

### 9.4 图片与数据来源

- 图 1、9、10：本文复现实验生成。
- 图 2~5：PatInspect 项目自带界面截图。
- 图 6：PatInspect 项目自带车辆合格证局部截图。
- 图 7：PatInspect 项目自带 `测试图#1` 的 6 张曲线字符图。
- 图 8：PatchCore 原论文架构图（`docs/images/paper_fig_02.png`）。
- odiff 图标与差异图：`diffimg图像差分检测_2603170732/assets/` 与本次复现生成。
- 合成数据与脚本：`docs/assets/patinspect-vs-patchcore/source/`。

> 复现实验只用于机制对比，不代表任何产线的精度、节拍或误报率结论。
