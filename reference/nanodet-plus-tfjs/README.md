# NanoDet-Plus TF.js 复刻版（织带缺陷 OK/NG 分类）

参考 `nanodet-main` 的 TensorFlow.js 工程约定，将 `nanodet-plus` 的任务适配到 **TensorFlow.js 平台**，并使用 `2806-P1-织带缺陷_2612071658` 数据集完成训练。**训练默认使用 WebGPU 后端。**

## 设计取舍

| 项目 | 说明 |
|---|---|
| 任务 | 原 NanoDet-Plus 是目标检测器，需要 bbox 标注；本数据集只有 `OK/`(29 张) 与 `NG/`(34 张) 图像级标签，**没有任何边界框文件** |
| 结论 | 按确认结果改为**图像级 OK/NG 缺陷分类**，在 TF.js 中训练 CNN |
| 输出 | 兼容 `nanodet-main` 的结果结构：`box / boxRaw / center / centerRaw / score / class / label / strideSize`；分类无真实框，按确认结果把**整张图作为一个框**输出 |
| 训练后端 | **WebGPU**：Node 原生 WebGPU 模块在本机崩溃，且纯 JS CPU 训练很慢，因此由 Node 启动 Chrome，在浏览器页面中用 `@tensorflow/tfjs-backend-webgpu` 训练；CPU 路径保留作后备 |

## 目录结构

```
nanodet-plus-tfjs/
├─ config.js            # 配置（类别、输入尺寸、超参数、模型路径）
├─ train-webgpu.js      # WebGPU 训练入口（Puppeteer + 本地 HTTP 服务）
├─ train.js             # CPU 后备训练入口
├─ predict.js           # 推理：单图 / 整目录，输出 NanoDet 风格结果并画图
├─ signature.js         # 模型结构分析（参考 nanodet-main/signature.js）
├─ browser/
│  └─ train-browser.js  # 浏览器端 WebGPU 训练逻辑
├─ src/
│  ├─ dataset.js        # JPEG 解码、缩放、翻转/亮度增强、训练/验证划分
│  ├─ model.js          # TF.js 卷积分类模型 + 结果封装（CPU 路径）
│  └─ io.js             # 自定义 IOHandler：保存/加载 model.json + weights.bin
├─ models/              # 训练产物：model.json, weights.bin
└─ samples/out/         # 推理绘制结果图
```

## 环境

- Node.js ≥ 18
- Chrome 或 Edge（WebGPU 需要**非无头**模式且页面为 localhost 安全上下文；无头 Chrome 不暴露 `navigator.gpu`）
- 若浏览器不在默认位置，设置环境变量 `CHROME_PATH`

## 使用

```bash
cd nanodet-plus-tfjs
npm install

# WebGPU 训练（默认 60 epoch，约 20 秒；会短暂打开 Chrome 窗口）
npm run train:webgpu
node train-webgpu.js --epochs 100 --batch 16
CHROME_PATH="D:\path\to\chrome.exe" npm run train:webgpu

# CPU 后备训练（纯 JS，约 27 秒/epoch）
npm run train

# 查看模型结构
npm run signature

# 推理单图（结果图写入 samples/out/）
npm run predict -- "../2806-P1-织带缺陷_2612071658/NG/织带区域1_20261207_165752_033.jpg"

# 批量推理整个目录
node predict.js "../2806-P1-织带缺陷_2612071658/OK"
```

## 配置说明（config.js）

- `inputSize: 64`：原图约 643×643，缩放到 64×64
- `classNames: ['OK', 'NG']`：sigmoid 输出 ≥ 0.5 判为 NG（缺陷）
- `augment`：水平/垂直翻转 + 亮度扰动（按**每张图**一次，而不是逐像素）
- `epochs: 60`、`batchSize: 16`、`learningRate: 0.003`
- `minScore / maxResults / scaleBox / activateScore`：保留 `nanodet-main` 的同名推理选项字段

## 训练结果（WebGPU，60 epoch）

- 验证集（13 张）：最佳 valAcc **84.6%**，valLoss **0.4506**
- 全数据集推理：OK **22/29** 正确，NG **31/34** 正确，整体 **84.1%**

模型保存为 `models/model.json` + `models/weights.bin`，可由 `predict.js` 在 Node 中加载（兼容 TF.js layers 格式）。

## 实现细节

- `train-webgpu.js` 起本地 HTTP 服务提供 TF.js UMD 包、浏览器训练脚本和图片，Puppeteer 驱动 Chrome 访问 localhost 页面；训练完成后把 `modelTopology / weightSpecs / weights` 回传 Node 落盘。
- 浏览器端用 `createImageBitmap` + canvas 解码缩放到 64×64；每轮重新采样并做翻转/亮度增强，按类别加权训练，按验证集准确率（损失作同分决胜）保存最佳 checkpoint。
- `src/io.js` 实现 `tf.io.IOHandler` 的 `save/load`，不依赖 `@tensorflow/tfjs-node` 的原生绑定。
- `predict.js` 用 `jpeg-js` 解码/编码并画整图框（红=NG，绿=OK）。

## 限制

- 当前是**图像级分类**，不是 NanoDet 的 bbox 检测/定位；若要恢复检测能力，需补充 XML/COCO 格式 bbox 标注并改用检测头与损失。
- WebGPU 训练需要可见 Chrome 窗口；无头模式下 `navigator.gpu` 不可用。
- `@tensorflow/tfjs-node` 在 Node 24 + Windows 下无法编译原生绑定，`webgpu` Node 包在本机 `requestAdapter()` 时崩溃，故采用浏览器 WebGPU 方案。
- 样本量小（63 张），准确率受随机划分与增强影响。

## 参考

- `nanodet-main`：TF.js 推理与结果解析约定
- `nanodet-plus`：原始 PyTorch NanoDet-Plus 工程与 `nanodet_custom_xml_dataset.yml`
- 数据集：`2806-P1-织带缺陷_2612071658`
