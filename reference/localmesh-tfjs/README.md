# LocalMesh-TFJS：基于 D2S 图像的局部形变模板匹配复刻

用 **TensorFlow.js（`@tensorflow/tfjs` 4.22）** 复刻 YFVision LocalMesh 的核心流程，图像取自 `C:\Users\Lenovo\Downloads\Compressed` 中的 MVTec **D2S** 数据集压缩包。核心库无深度学习模型、无需 Halcon 授权，可在 Node.js（CPU 后端）和浏览器（WebGL 后端）运行。

## 实测结果速览

- **真实 D2S 多目标基准**：10 张测试图（`D2S_000800`–`D2S_000809`）× 每张 3 个包装袋 = **30/30 目标命中**（以原图中心距离 140 px、1 对 1 匹配判定），检出 30 个，**召回率 100%、精度 100%**。
- **Node 测试**（`npm test`）：全部通过。恒等映射 NCC = `1.0000`；受控高斯局部压痕下 NCC 由 `0.752` 提升到 `0.767`、网格映射 RMSE 由 `3.08 px` 降至 `2.74 px`；真实场景测试无新增张量泄漏。
- **Node 批量基准**（`npm run benchmark`）：30/30 命中，`matchLocalMesh` 内部计算平均约 **655 ms/图**（Node 纯 CPU 后端）。
- **无头 Chrome（WebGL）端到端验证**（`npm run verify:browser`）：首屏检出 3 个目标；10 图浏览器批量基准 **30/30**（总耗时约 10.8 s）；14 px 局部形变对比实验中平均 NCC 由 `0.5864`（仿射）提升到 `0.5887`（LocalMesh）；重复运行张量数稳定为 `4 → 4`，页面 0 异常。

> 关于 NCC 增益的说明：D2S 真实包装袋在相机下大多接近**刚性旋转/轻微透视**（且存在随视角变化的包装高光），局部网格精化在全局阻尼保护下只产生温和修正（10 图平均 NCC 增益约 `+0.00144`），这符合“无形变时不强行拉歪模板”的正则目标。非刚体形变恢复效果在受控高斯形变测试和页面「局部褶皱恢复对比实验」中单独展示。

![浏览器 Demo 实测截图](docs/browser-demo.png)

## 图像来源与模板制作

`C:\Users\Lenovo\Downloads\Compressed` 中没有散装图片，而是 D2S 数据集归档文件（含 4.1 GB 的 `d2s_amodal_images_v1.tar.xz` 和 `d2s_amodal_annotations_v1.tar.xz`）。本项目按编号流式精确提取了 `D2S_000800`–`D2S_000809` 共 10 张场景图（1920×1440，共约 1.8 MB），**没有全量解压归档**。

选择 800–809 号段的原因：每张图都标注了 3 个 **Cocoba（Frühstückskakao，可可粉）软包装袋**，与 YFVision LocalMesh 示例中的 cocoa_packages 包装袋属于同类软包装形态，天然带褶皱、旋转和透视差异。

模板取自 `D2S_000800.jpg` 中 `[745, 125, 349, 609]` 的包装袋，用标注中的 **COCO 压缩 RLE 分割掩码**精确裁出前景（剔除棕色桌面背景），最终模板尺寸 `349×609`。

如需从原压缩包重新生成资产（需要 Python + numpy + Pillow，全程流式读取，不整包解压）：

```bash
python tools/prepare_assets.py --dir "C:/Users/Lenovo/Downloads/Compressed"
```

## LocalMesh 流程复刻（对应 YFVision 五步原理）

1. **原图 + 模板**：输入场景张量缩放至工作尺寸（默认最长边 640），模板按 `baseScale` 同步缩放并保留前景掩码；后续所有映射与 NCC 在工作坐标系进行，结果可换算回原图坐标。
2. **全局仿射粗定位**：
   - 梯度方向直方图主方向 + 旋转归一化的 12×12 灰度块描述子（144 维、去均值单位化），用 TF.js **`tf.matMul`** 计算余弦相似矩阵。
   - **确定性多实例相似假设投票**：在空间分散的种子关键点对上穷举相似变换（限制尺度比 0.75–1.35），统计局部特征内点并做最小二乘相似拟合；每找到 1 个实例，屏蔽其覆盖的场景关键点并继续找下一实例，天然支持同类多目标重复纹理（无需 Lowe 比率测试误杀跨实例匹配）。
   - 局部姿态精化 `refineAffinePose`：小平移搜索 + 角度/尺度/平移坐标下降，最大化带掩码的全局 NCC，得到 `{cx, cy, theta, scale}`。
3. **4×4 控制网格局部精化**：
   - 网格节点在模板与场景间按仿射关系初始化；从模板局部图像梯度计算节点法向 `n`（弱纹理处回退到横向）。
   - **1D NCC 搜索 + 抛物线亚像素**：每个节点沿法向 `n` 做一维块 NCC 搜索并拟合抛物线亚像素偏移；为克服单方向搜索的“孔径问题”，随后沿切向 `t` 做较短半径的交叉 1D 校正（可通过增大/缩小搜索半径做多轮由粗到细精化）。
   - **正则与限幅**：按节点匹配置信度和前景占比加权的邻域位移平滑（`smoothness` 控制平滑强度）+ 二次位移曲率约束，并把节点位移范数限制在 `maxDeformation` 内。
   - **全局阻尼保护**：在候选融合系数 `α ∈ {1, 0.85, ..., 0}` 中选择使**全局掩码 NCC** 最大的位移场缩放比例，`α=0` 时退化为纯仿射映射，保证最终 NCC 不低于仿射精化基线。
4. **位移场 + 校正图**：模板任意点 `(u,v)` 的映射为“仿射映射 + 节点位移场双线性插值”；用自实现的 TF.js 双线性重采样算子 `bilinearSample`（基于 `tf.gather` 与权重加权，支持 `[H,W,C]` 张量）通过 `renderRectified` 生成校正图 `ImageRectified` 及对应的仿射校正对照图。
5. **匹配结果**：返回每个目标的 `score`（精化 NCC）、`affineScore`（仿射 NCC）、`nccGain`、控制节点坐标、弯曲网格折线 `gridLines`、四角点、原图坐标包围与中心位置，以及分阶段耗时。

### 与原 YFVision 实现的工程取舍（如实说明）

- **粗定位没有用多角度大核模板滑窗或 FFT**：实测当前环境 `@tensorflow/tfjs` 4.22 纯 CPU 后端上，`tf.spectral` 复数 FFT 在 360×480 / 512×512 测试下长时间不返回；大模板 `conv2d` 单次滑窗约 1.2 s。因此改为稀疏特征 + TF.js 矩阵匹配 + 确定性相似投票做全局粗定位，仍是纯传统几何匹配（非深度学习），且对软包装非刚体局部形变更稳健。
- **TF.js 与 TypedArray 的分工**：图像缩放、掩码/灰度张量、特征描述子矩阵匹配、最终校正图与褶皱形变的双线性张量重采样均使用 TF.js 张量算子；局部控制节点的法向/切向一维搜索内循环在预取的 `Float32Array` 灰度图上按同一 NCC 公式计算，避免了纯 JS CPU 后端每轮数十个小算子的调度开销（优化前局部精化约 1.8 s/图，优化后约几十毫秒）。

## 快速开始

环境：Node.js ≥ 18（已在 Node 22 验证）。已附带离线 `vendor/tf.min.js`，浏览器 Demo 不依赖 CDN。

```bash
npm install
npm test                 # 单元 + 真实图像测试
npm run demo:node        # Node 最小演示，输出叠加图与校正图到 outputs/
node demo/node-demo.js --docs   # 重新生成 README 用的 docs/ 示例图
npm run benchmark        # 10 张 D2S · 30 目标基准，写 outputs/benchmark.json
npm run serve            # 启动 http://127.0.0.1:5175
```

浏览器打开 `http://127.0.0.1:5175` 后可使用：

- 切换 10 张内置 D2S 场景或上传自己的图片；
- 调整控制网格尺寸（默认 4×4）、最大目标数、最大形变位移、平滑强度，显示/隐藏 GT 标注中心十字参考点；
- 主画布用**实线绘制变形后的控制网格**、**虚线绘制仿射四边形**，点击“目标 #1/#2/#3”查看对应 LocalMesh 校正图与仿射校正对比；
- 「施加局部形变并对比」：固定同一组粗位姿，在 TF.js 中生成平滑局部褶皱形变场，比较仿射精化与 LocalMesh 局部精化的 NCC；
- 「批量基准：10 张 D2S · 30 个目标」：在浏览器内实时复测召回率与精度。

无头 Chrome 自动化端到端验证（需要本机安装 Chrome 或 Edge，可用环境变量 `CHROME_PATH` 指定路径）：

```bash
npm run verify:browser          # 默认尝试 WebGL（SwiftShader），含 10 图浏览器基准并保存 docs/browser-demo.png
node scripts/verify-browser.js --cpu   # 指定 CPU 后端验证
```

## 目录与核心 API

```text
src/localmesh.js          # 核心算法（UMD：Node require 或浏览器 window.LocalMeshTFJS）
index.js                  # CommonJS 入口
demo/app.js               # 浏览器交互与可视化
index.html                # 浏览器 Demo 页面
demo/common.js, png.js    # Node 图像读取、GT 评测与纯 zlib PNG 编码/绘图
demo/node-demo.js         # Node 可视化演示脚本
demo/benchmark.js         # Node 10 图基准
test/localmesh.test.js    # 自动化测试
tools/prepare_assets.py   # 从 Compressed 归档流式提取图像/掩码/标注基准
scripts/serve.js          # 零依赖静态服务器
scripts/verify-browser.js # 基于 Chrome DevTools Protocol 的无头浏览器端到端验证
assets/                   # D2S 10 张测试图、模板 PNG/掩码、原始像素缓存与 GT 质心清单
vendor/tf.min.js          # 离线 TF.js 4.22
```

Node / 浏览器 API：

```js
const LM = require('./index.js');

// 1) 全局多目标匹配（scene/template/mask 均为 tf.Tensor，图像 [H,W,3]，掩码 [H,W] 0..1 或 0..255）
const res = await LM.matchLocalMesh(sceneRgb, templateRgb, templateMask, {
  maxTargets: 3, gridSize: 4, maxDeformation: 16, smoothness: 19, maxDim: 640
});
// res.matches[i]: { score, affineScore, nccGain, cx, cy, centerNatural, gridLinesNatural, nodes, mapPoint, ... }

// 2) 已知粗位姿时的局部形变精化（pose 在工作场景坐标下）
const r = await LM.refineFromPose(sceneRgb, templateRgb, templateMask, { cx, cy, theta, scale }, { baseScale: 1 / 3 });

// 3) 用 TF.js 双线性采样渲染校正图（输入 scene 尺寸与 match.workingSize 不一致时自动缩放）
const rect = LM.renderRectified(sceneRgb, res.matches[0], tw, th); // 用完调用 rect.dispose()

// 4) 生成平滑合成褶皱形变（用于局部形变鲁棒性测试）
const warped = LM.applySyntheticWrinkle(sceneRgb, { amplitude: 14, wavelength: 150, seed: 42 });
```

注意：`match.mapPoint(u, v)` 使用的是**模板工作尺寸与场景工作尺寸坐标**（`res.templateWorkingSize` 与 `res.workingSize`），`mapPoint` 为函数属性，`JSON.stringify` 时会自动忽略。所有由 `renderRectified` / `applySyntheticWrinkle` 返回的张量由调用方负责 `dispose()`。
