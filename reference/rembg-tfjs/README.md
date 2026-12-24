# rembg-tfjs

用 TensorFlow.js 复刻 [rembg](https://github.com/danielgatis/rembg) 的图像去背景流程：把 rembg 的 U2Net 系列 ONNX 模型转成 TF.js 可执行的图与权重，在浏览器或 Node 里跑纯前端推理，不依赖 onnxruntime，也不上传图片。

参考源为 `rembg-main`（rembg 本体，Python + onnxruntime + pymatting），本目录只做推理链路的等价实现，不参与主工程运行与打包。

## 目录

```
rembg-tfjs/
├── src/
│   ├── graph.js        ONNX 子集图执行器（Conv/Relu/Sigmoid/Add/Concat/MaxPool/Resize）
│   ├── preprocess.js   Pillow 兼容的 Lanczos3 缩放 + rembg 的 LUT 归一化
│   ├── postprocess.js  最小最大归一化、掩膜缩放
│   ├── cutout.js       掩膜后处理（开运算+高斯）、naive 抠图、背景合成
│   ├── session.js      会话层，对标 BaseSession.predict / bg.remove
│   ├── png.js          极简 PNG 读写（Node 侧用，无原生依赖）
│   └── index.js        对外导出
├── tools/
│   ├── convert_onnx.py ONNX → graph.json + weights.bin + manifest.json
│   ├── make_fixture.py 用 onnxruntime 生成数值对齐夹具
│   ├── check_stages.js 分阶段定位偏差（预处理 / 图执行）
│   ├── build_browser.js 生成浏览器 IIFE 包
│   └── run_image.js    命令行抠图
├── test/               单元测试 + 数值对齐测试
├── demo/               浏览器演示（拖拽图片即可）
└── models/u2net/       转换产物（weights.bin 是大文件，不入库）
```

## 快速开始

```bash
# 1. 准备模型：任选一个 rembg 的 onnx（u2net / u2netp / silueta 均可）
python tools/convert_onnx.py u2net.onnx -o models/u2net

# 2. 生成数值对齐夹具（可选，需要 onnxruntime）
python tools/make_fixture.py u2net.onnx path/to/example.jpg

# 3. 跑测试
node test/run_all.js

# 4. 命令行抠图（PNG 入、PNG 出）
node tools/run_image.js input.png out

# 5. 浏览器演示
node tools/build_browser.js && npx http-server . -p 5176
# 打开 http://localhost:5176/demo/
```

Node 侧需要 `@tensorflow/tfjs`。本仓库为了不重复提交依赖，`test/tf.js` 会依次尝试本目录、`reference/sift-tfjs`、`reference/patchcore-tfjs` 的安装；也可以自行 `npm install`。

## 转换器做了什么

rembg 的 onnx 是 PyTorch 导出的 opset 11 图，1055 个节点里有 684 个只用来算 Resize 的目标尺寸。转换时：

1. **消掉形状脚手架**。`Shape/Gather/Unsqueeze/Slice/Cast/Constant` 与跟随的 `Concat` 不进入执行图，但它们的值不能直接丢：RSU 块里有一部分 Resize 的目标尺寸取自**另一路**特征图的形状，硬编码“2 倍上采样”会把 160x160 错放成 320x320，直到下游 Concat 才报形状不一致。转换器对脚手架做常量求值，把每个 Resize 的实际 `[H, W]` 写进图里。
2. **改成 NHWC**。Conv 权重 `[O, I, kh, kw]` 转成 `[kh, kw, I, O]`，Concat 的 `axis=1` 改成 `3`，`Shape` 记录的形状也一并转成 NHWC。转换阶段还按拓扑序重算了一遍形状，并与 `onnx.shape_inference` 交叉校验（292 个张量零差异）。
3. **只保留执行器支持的算子**。最终 371 个节点：Conv 119、Relu 112、Concat 51、Resize 38、MaxPool 33、Add 11、Sigmoid 7。遇到不支持的算子或属性（group≠1 卷积、带 pad 的 MaxPool、非双线性 Resize）直接报错，不做静默降级。

## 复刻时踩到的两个坑

**`tf.image.resizeBilinear` 默认不是半像素对齐。** tfjs 第 4 个参数 `halfPixelCenters` 默认 `false`，采样点取 `dst * in/out`；PyTorch 导出的是 `pytorch_half_pixel`，即 `(dst + 0.5) * in/out - 0.5`。差这半个像素，每过一次 Resize 就积累一点，实测第一个 Resize（10→20）就有 0.6 的最大偏差，最终掩膜 IoU 只有 0.81。显式传 `halfPixelCenters = true` 后，中间张量逐层对齐到 1e-5 量级。

**Pillow 的 Lanczos 是两趟 8 bit 的。** 只在一趟里累加浮点、最后统一取整，会让高对比边缘的振铃跨趟累积，个别像素相差 20 级。Pillow 每趟都会截断回 8 bit，复刻时必须在横向那趟就 clamp/round，否则预处理就带来 0.35 的归一化误差。

## 数值验证

夹具为 `rembg-main/examples/girl-1.jpg` 居中裁剪到 240x180（非正方形，同时覆盖放大 320 与缩小回原图两条缩放路径）。

| 环节 | 对比对象 | 结果 |
| --- | --- | --- |
| PNG 解码 | Pillow 打开同一文件 | 逐像素完全一致 |
| Lanczos 缩放 | `Image.resize(320, LANCZOS)` | max 1 级，mean 0.00，超 2 级的像素 0 |
| 归一化 | rembg `BaseSession.normalize` | max 1.75e-2（即 1 个灰度级），mean 2.8e-7 |
| 模型输出 | onnxruntime CPU | max\|Δ\| 1.48e-4，mean\|Δ\| 5.1e-7 |
| 最终掩膜 | rembg `U2netSession.predict` | 超 2 级的像素 0.000%，max\|Δ\| 1 |
| 端到端抠图 | rembg `-i` | 前景占比同为 18.7% |
| 命令行产物 | `ref_mask.png` 逐像素 | max 1，mean 0.0005，超差 0 像素 |

中间张量按节点序号抽样比对（`tools/check_stages.js` 与 onnxruntime 的 taps 对比）显示：首个 Resize 之前的卷积输出就已经到 2e-6，修复半像素问题后全链路保持在 1e-5 量级。

## 性能

| 环境 | 320x320 单张 | 说明 |
| --- | --- | --- |
| Node + tfjs CPU 后端 | 约 207 s | 纯 JS 实现，仅为可用性验证，不具备实用速度 |
| 浏览器 WebGL / WebGPU | 未实测 | 44M 参数、168 MB 权重，建议用独显并通过 `--force-high-performance-gpu` 启动 |

CPU 后端下单次推理 207 秒是预期结果（119 层卷积逐层 JS 循环），本目录的定位是算法与数值等价性验证，实际部署应走 WebGL/WebGPU 或直接用 onnxruntime。

## 能力边界

已实现，与 rembg 行为对齐：

- U2Net 系列 ONNX 的推理链路（u2net 实测；u2netp、silueta 同架构、同一转换器适用，未单独验证数值）
- 预处理：`convert("RGB")` → Lanczos 缩放到 320 → 按全图最大像素值做 LUT → ImageNet 均值方差
- 后处理：最小最大归一化 → 截断取整 → Lanczos 缩回原图尺寸
- 掩膜后处理 `post_process`：3x3 十字开运算 + 高斯 σ=2 + 阈值 127
- 抠图：`naive_cutout`（逐通道混合，RGB 会被 alpha 预乘，与 Pillow `Image.composite` 一致）、`putalpha_cutout`、`apply_background_color`

未实现，调用会走替代路径或直接报错：

- **alpha matting**（`pymatting` 闭式抠图）与 **decontaminate**（前景色估计）：都依赖大规模稀疏线性方程组求解，纯浏览器算力预算内不现实，`remove()` 不收这两个参数
- **ViTMatte 精修**：同样未接入
- **图像 IO**：Node 侧只有 8 bit 非隔行 PNG 解码，JPEG/HEIF/AVIF 需要先转 PNG；EXIF 方向未处理（`fix_image_orientation` 未复刻）；ICC 色彩配置未保留
- **其他会话**：BiRefNet、BRIA、SAM、withoutbg、atlascloud 等模型未适配（BRIA/SAM 结构不同，atlascloud 是远程服务）
- **多掩膜**：`u2net_cloth_seg` 返回多块掩膜并纵向拼接的逻辑未复刻

## 与 rembg 的对应关系

| rembg (Python) | 本目录 (JS) |
| --- | --- |
| `BaseSession.normalize` | `src/preprocess.js` `preprocess()` |
| `U2netSession.predict` | `src/session.js` `U2netSession.predict()` |
| `bg.post_process` | `src/cutout.js` `postProcessMask()` |
| `bg.naive_cutout` / `putalpha_cutout` / `apply_background_color` | `src/cutout.js` 同名函数 |
| `bg.remove` | `src/session.js` `U2netSession.remove()` |
| `onnxruntime.InferenceSession` | `src/graph.js` `GraphModel`（逐节点执行转换后的图） |

## 相关文档

- 参考工程总览：[../REFERENCE.md](../REFERENCE.md)
- 上游项目：`rembg-main`（Python 参考实现）
