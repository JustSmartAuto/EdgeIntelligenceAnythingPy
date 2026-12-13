# yolo26-tfjs

[YOLO26](https://docs.ultralytics.com/models/yolo26) 完整模型架构的 **TensorFlow.js** 实现，按
`reference/ultralytics-main` 的 `cfg/models/26/yolo26.yaml` 与 `nn/modules` 逐模块移植。

> 定位：**结构 / 前向计算图**（可加载权重做推理），不包含训练逻辑。权重用 0 初始化，仅用于
> 校验结构正确性；真实推理需把 PyTorch 权重转换后灌入（见文末）。

## 验证结果（与 ultralytics 真实模型逐位一致）

参数量（`m.parameters().numel()`，含 BN 的 γ/β，不含 running_mean/var）：

| scale | 参数量 | 官方 yaml 标注 | 结果 |
|-------|--------|----------------|------|
| n | 2,572,280 | 2,572,280 | ✔ |
| s | 10,009,784 | 10,009,784 | ✔ |
| m | 21,896,248 | 21,896,248 | ✔ |
| l | 26,299,704 | 26,299,704 | ✔ |
| x | 58,993,368 | 58,993,368 | ✔ |

前向（`n`，输入 `[1,64,64,3]`，end2end 推理）输出 `[1,84,6]`（84 = 8²+4²+2² 个 anchor，top-k 上限 300）。
strides = `[8, 16, 32]`，nc = 80，reg_max = 1，end2end = True。

> 注：yaml 里的 “260 layers” 是 ultralytics 对**叶子 nn.Module** 的计数（把 `BatchNorm2d` / `SiLU`
> 也算成独立层）。本实现把 `Conv + BN + SiLU` 折叠进一个 `Conv` 模块，故叶子计数口径不同；
> **参数量**是结构等价性的硬指标，已全部对齐。

## 目录结构

```
yolo26-tfjs/
├── index.js            # UMD 入口（Node require / 浏览器全局 window.YOLO26）+ buildFromYaml 便捷方法
├── index.html          # 浏览器 Demo（CDN 加载 tfjs，内嵌 yaml，可直接双击打开）
├── package.json
├── configs/            # 从 ultralytics-main/cfg/models/26/ 拷贝的 11 份 yaml
├── demo/
│   └── node-demo.js    # Node 冒烟测试：构建 n 尺度 → 校验参数/stride → 跑前向
└── src/
    ├── core.js         # Module 基类（addParam/addBuffer/numParams/dispose）、Sequential、ModuleList、
    │                   #   makeDivisible、autopad（支持 int / 数组 kernel）、全局唯一变量名
    ├── ops.js          # Conv / ConvBias / DWConv / Concat / Upsample（NHWC，显式对称 pad + valid 卷积）
    ├── block.js        # Bottleneck / C2f / C3 / C3k / C3k2 / SPPF / Attention / PSABlock / PSA / C2PSA
    ├── head.js         # DFL / makeAnchors / dist2bbox / Detect（end2end 双分支 + 后处理 topk）
    ├── yaml.js         # 极简 YAML 解析器（ultralytics 配置子集）
    └── model.js        # parseConfig（对齐 tasks.py:parse_model）+ buildModel + YOLOModel 前向执行器
```

## 设计要点

- **NHWC 内部布局**：所有张量通道在后，贴合 TF.js 原生布局；模型输入为 `[B, H, W, C]`。
  PyTorch 的 `dim=1`（通道）一律映射到 axis `-1`。
- **显式对称 padding + `valid` 卷积**：避免 TF.js `'same'` 在 stride=2 时的非对称补边与
  PyTorch 不一致；`autopad` 支持标量与 `[kh, kw]` 数组 kernel。
- **手写 `tf.Variable` 注册表**：不依赖 tfjs Layers API，镜像 PyTorch `nn.Module`：
  - `addParam` → 可训练参数，计入 `numParams()`；
  - `addBuffer` → BN running_mean/var 等不可训练常量，参与 `dispose` 但不计参数量（与
    PyTorch `parameters()` 语义一致）；
  - 每个变量名全局唯一（`_varCounter` 后缀），规避 TF.js 重名报错。
- **`sub(name, mod)` 替换语义**：同名子模块二次注册时会先移除并 `dispose` 旧模块，避免
  `C3k2` / `C3k` 在 `super()` 后重建 `m` 时旧参数被重复统计。
- **`parseConfig`** 完整移植 `tasks.py:parse_model`：`scales` 复合缩放（depth/width/max_channels）、
  `base_modules` / `repeat_modules`、`C3k2` 在 `m/l/x` 尺度强制 `c3k=True`、通道与 stride 传播、
  `f=-1` 取上一层输出。
- **Detect**：`reg_max=1` 时 DFL 退化为恒等；`end2end=True` 构建 one2many + one2one 两条头，
  推理默认走 one2one 并经 `postprocess` top-k 输出 `[B, k, 6]`（`xyxy, conf, cls`）。

## 运行

### Node 冒烟测试

```bash
cd reference/yolo26-tfjs
# 复用已有 tfjs 安装（本目录未单独 npm install）：
$env:NODE_PATH = "..\nanodet-plus-tfjs\node_modules"   # PowerShell
node demo/node-demo.js
```

期望末尾输出 `ALL CHECKS PASSED`（顶层层数=24、参数量=2,572,280、strides=[8,16,32]、前向 shape=[1,84,6]）。

### 浏览器 Demo

直接用浏览器打开 `index.html` 即可（tfjs 从 CDN 加载，yaml 内嵌，无需本地服务器）。
选择 scale 与输入边长，点击「构建并前向」。支持 WebGL / WebGPU 后端。

### 代码调用

```js
const YOLO26 = require('./index.js');           // Node
// 或浏览器：<script> 加载 src/*.js 与 index.js 后使用全局 YOLO26

const model = await YOLO26.buildFromYaml('configs/yolo26.yaml', { scale: 'n' });
const out = model.forward(tf.zeros([1, 64, 64, 3])); // [1, 84, 6]
console.log(model.numParams());                     // 2572280
model.dispose();
```

## 关于权重与真实推理

当前所有权重初始化为 0，输出数值无意义，仅用于验证计算图与参数量。要做真实检测：

1. 用 `reference/ultralytics-main` 导出 PyTorch 权重（按模块名 / 张量名）；
2. 注意 TF.js 卷积权重为 **HWIO** `[kH, kW, in/g, out]`，PyTorch 为 **OIHW**
   `[out, in/g, kH, kW]`，需 `permute(2,3,1,0)`；depthwise 权重需额外调整为
   `[kH, kW, in, mult]`；
3. BN 的 γ/β/running_mean/running_var 按通道 `[C]` 直接拷贝。

（本仓库暂未提供权重转换脚本。）

---

## 本项目集成（TrainingWeb/yolo26）

本目录是上述参考工程的完整副本，并补全了训练与推理，作为训练页「YOLO26 训练 / 推理工作台」：

- **新增任务头**：`src/heads.js` 提供 `Classify`（全局池化 + 1280 维卷积 + 线性层）与
  `SemanticSegment`（P3 分类器 + 8× 上采样），`src/model.js` 的 `parseConfig` 已支持这两种头。
- **训练能力**：`src/loss.js` 提供分类交叉熵（标签平滑）、检测损失（IoU top-k 分配 + BCE + CIoU）、
  语义分割交叉熵，以及 mAP@0.5、像素准确率与 mIoU。优化器为 Adam + 余弦退火，支持权重衰减。
- **训练前置**：`Conv` 使用 He 正态初始化，`BatchNorm` 在训练态使用当前 batch 统计并更新
  running 统计，避免 0 初始化导致无法学习。
- **工作台**：`index.html` + `app.js`，按 `?task=classify|locate|segment` 选择配置；支持数据集管理器、
  本地目录和 16 张内置合成图；训练后可直接推理（Top-5 / 检测框 / 彩色掩码）。
- **模型格式**：导出 `yolo26-<task>-manifest.json` + `weights.bin`，包含 YAML 配置、类别、输入尺寸、
  参数顺序与 BN running 统计；`app.js` 可重新导入继续推理。
- **接入位置**：`TrainingWeb/js/yolo26-panel.js` + `train.html` 的卡片与弹层；入口始终按当前训练任务打开。

### 浏览器使用

1. 训练页选择分类 / 定位 / 分割，点击「YOLO26 训练 / 推理工作台」；
2. 加载数据集或点击「载入内置演示数据」；
3. 选择尺度（建议 n）、输入尺寸（128）与 epoch（演示 1 即可），开始训练；
4. 训练完成后选择图片推理，或导出模型。

> 注意：浏览器训练速度受 WebGL/WebGPU 与输入尺寸影响，定位/分割建议先用小尺寸和少量 epoch 验证流程；
> YOLO26 结构源自 Ultralytics（AGPL-3.0），仅用于内部验证与研究。
