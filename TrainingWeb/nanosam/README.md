# NanoSAM / MobileSAM · TensorFlow.js 移植

把 [`../../nvidia-docs/nanosam-main`](../../nvidia-docs/nanosam-main) 的**提示式分割**（点/框提示 → 掩码）移植到 TensorFlow.js（WebGPU 优先，WebGL/CPU 回退），可直接加载该工程自带的 `assets/mobile_sam.pt`（MobileSAM ViT-T）权重。

- 参考工程模式：[`../vit-mnist-tfjs_2612111155/vit-mnist-tfjs`](../vit-mnist-tfjs_2612111155/vit-mnist-tfjs)（CommonJS/UMD，无打包器，Node 编排 + 浏览器跑 WebGPU）
- 模型来源：`nanosam/mobile_sam/build_sam.py::build_sam_vit_t`
  TinyViT(img=1024, embed=[64,128,160,320], depths=[2,2,6,2], heads=[2,4,5,10], win=[7,7,14,7])
  \+ PromptEncoder(embed=256, mask_in_chans=16) + MaskDecoder(256, TwoWayTransformer(depth=2, heads=8, mlp=2048))
- 导出权重：**9,796,528** 参数 / **37.37 MB**（float32，BatchNorm 已折叠；未使用的 ImageNet 分类头不导出）

## 目录

```
nanosam-tfjs/
├── config.js                  # 超参、路径、示例图尺寸
├── scripts/
│   ├── convert_weights.py     # PyTorch state_dict -> weights.bin + manifest.json
│   ├── export_reference.py    # 生成 PyTorch 参考输出（特征/mask/得分/掩码）
│   └── dump_stages.py         # 导出各阶段中间张量，配合 --stagedebug 定位偏差
├── src/
│   ├── ops.js                 # GELU(erf)/LayerNorm/卷积/转置卷积/双线性缩放
│   ├── weights.js             # 权重包加载（Node fs / 浏览器 fetch）
│   ├── tinyvit.js             # TinyViT 图像编码器（窗口注意力 + MBConv + neck）
│   ├── prompt-encoder.js      # 点/框/掩码提示编码
│   ├── mask-decoder.js        # TwoWayTransformer + 掩码上采样 + 超网络
│   └── sam.js                 # 预处理/编码/解码/后处理封装
├── browser/
│   ├── demo.html              # 交互页面
│   └── demo.js                # 点提示/框选/参考对齐逻辑
├── serve-demo.js              # 静态服务（含 TF.js 离线回退）
├── predict.js                 # Puppeteer 编排：浏览器内推理 + 与 PyTorch 对齐
├── verify-browser.js          # 交互自动验证（点击/拖框/对齐）
├── models/                    # weights.bin / manifest.json / reference/*
└── outputs/                   # 验证截图（不入库）
```

## 快速开始

依赖：Node ≥ 18、Chrome/Edge（WebGPU）。Python 侧只在**重新生成权重/参考数据**时需要（`torch` + `timm`，仓库根 `.venv` 已具备）。

```bash
# 0) Node 依赖（离线环境可跳过：serve-demo 会自动回退到 TrainingWeb/vendor/tfjs）
npm install

# 1) 生成权重包（约 40 秒）
<repo>/.venv/Scripts/python.exe scripts/convert_weights.py

# 2) 生成 PyTorch 参考输出（用于数值对齐，约 5 秒）
<repo>/.venv/Scripts/python.exe scripts/export_reference.py

# 3) 浏览器交互 Demo
node serve-demo.js            # http://127.0.0.1:8888/
node serve-demo.js --port 9000

# 4) 一键推理 + 数值对齐（无头 Chrome，输出截图到 outputs/）
node predict.js
node predict.js --no-shot --stagedebug    # 额外打印各阶段中间层偏差

# 5) 交互自动验证（模拟点提示、拖框、参考对齐）
node verify-browser.js
```

> 1024×1024 的 TinyViT 在纯 Node CPU 上会慢到不可用，因此推理固定在浏览器后端执行（`predict.js` 只做编排）。

## 与 PyTorch 的数值对齐

`predict.js` 会用**同一份**缩放后的输入像素（`models/reference/ref_input.u8`）跑两侧，逐项比较：

| 指标 | 结果 |
| --- | --- |
| 图像编码器特征 max\|Δ\| | `3.8e-6` |
| 特征 mean\|Δ\| | `2.2e-7` |
| 低分辨率 mask logits max\|Δ\| | `5.8e-4` |
| 3 个 mask 的得分差 | `0 / 0 / 0` |
| 上采样后二值掩码 IoU | `0.975 / 0.973 / 0.976` |

掩码 IoU 略小于 1 的原因：logits 与 PyTorch 只差 6e-4，而阈值在 0 附近，边界像素会被这点差异翻转。参考得分（PyTorch）：`0.9421 / 0.9683 / 0.9628`。

示例图：`nvidia-docs/nanosam-main/assets/dogs.jpg`（1180×760），缩放长边到 1024 → 输入 660×1024，右下补 0 到 1024×1024，提示框 `[100,100,850,759]`。

## 结构映射（PyTorch → TF.js）

| PyTorch | TF.js 实现 | 说明 |
| --- | --- | --- |
| `PatchEmbed` | `tinyvit.js::patchEmbed` | 2× Conv3x3/s2 + GELU；NCHW→NHWC |
| `MBConv` | `mbconv` | 1x1 → 3x3 深度可分离 → 1x1，残差后 GELU |
| `PatchMerging` | `patchMerging` | out_dim=320 时步长为 1（保持 64×64） |
| `Attention`（窗口） | `windowAttention` | 窗口切分/还原，QKV 拆头，softmax 前乘 `1/√d` |
| `TinyViTBlock` | `tinyvitBlock` | 注意力残差 → depthwise local_conv → MLP 残差 |
| `LayerNorm2d` | `ops.js::layerNorm2d` | 通道为最后一维的 LayerNorm（eps=1e-6） |
| `PositionEmbeddingRandom` | `prompt-encoder.js::peEncode` | sin/cos 各 128 维，随机高斯频率矩阵随权重导出 |
| `TwoWayTransformer` | `mask-decoder.js::twoWayTransformer` | 2 层双向注意力，首层 SelfAttn 无残差 |
| `ConvTranspose2d(k=2,s=2)` | `ops.js::convTranspose2x2` | TF.js 无原生转置卷积，按 4 个核位置矩阵乘后交错拼回 |
| `F.interpolate(bilinear)` | `ops.js::resizeBilinear` | 与 `align_corners=False` 语义一致 |

推理流程与 `mobile_sam/predictor.py` 对齐：保持长宽比缩放到长边 1024 → 归一化（mean `[123.675,116.28,103.53]`，std `[58.395,57.12,57.375]`）→ 右下补 0；点坐标按 `1024/max(w,h)` 缩放，框用角点 2/3 号嵌入、正点 1 号、负点 0 号；输出 256×256 logits → 上采样 1024 → 裁掉补边 → 双线性缩放回原图。

## 与 NanoSAM 原工程的差异

NanoSAM 面向 Jetson/TensorRT：ResNet18 编码器 + 量化 + 固定尺寸输入，并带 SAM 微调脚本。本目录是**运行时移植**，直接复现仓库里的 `mobile_sam.pt`（MobileSAM 的 ViT-T + 轻量解码器），因此：

- 编码器是 TinyViT 而不是 ResNet18；没有 TensorRT/ONNX 量化路径，没有 INT8/FP16 校准。
- 训练/微调流程不适用（SAM 只有推理权重），`scripts/` 里是权重转换与参考导出，不是训练脚本。
- 输入固定为 1024×1024（原工程按 TensorRT engine 的输入尺寸），掩码在 256×256 上预测后上采样。

## 性能（WebGPU，Chrome 无头，示例图）

| 阶段 | 耗时 |
| --- | --- |
| 图像编码（首次，含 shader 编译） | ~11–13 s |
| 提示解码（每次点/框） | ~0.8–1.0 s |
| PyTorch CPU 参考 | 编码 2.85 s / 解码 0.32 s |

编码只需一次，之后的点/框提示只跑解码器。回退到 WebGL/CPU 后编码会显著变慢，仅建议用于小图或冒烟测试。

## 复现过程中踩到的坑（都已修正）

1. **stride=2 的 3×3 卷积补边**：TF.js 的 `'same'` 会把多出的 1 像素补在右下，PyTorch `padding=1` 是左右对称补 1——采样位置整体错开 1 像素。改为显式补边后走 `'valid'`。
2. **`attention_biases` 实际不生效**：`build_sam_vit_t` 是「先 `eval()` 再 `load_state_dict`」，`eval()` 时缓存的 `self.ab` 仍是初始化的全 0，训练得到的相对位置偏置没有参与推理。权重包因此不导出 `ab`（与 PyTorch 参考输出一致）；若换成真正生效的权重，只需让 `convert_weights.py` 导出 `ab`，`tinyvit.js` 会自动乘加。
3. **`ConvTranspose2d` 的 bias**：`nn.ConvTranspose2d` 默认带 bias，漏掉会整体偏移一个常数（掩码阈值在 0，IoU 会直接崩到 0.18）。

## 本项目集成（TrainingWeb）

- `TrainingWeb/nanosam/` 是 `reference/nanosam-tfjs` 的完整副本：`src/`、`browser/demo` 改造成的 `index.html + demo.js`、`scripts/`、Node 入口与 README。
- 权重复用 `TrainingWeb/models/nanosam`（manifest.json + weights.bin），不再重复存放 39MB 二进制。
- 浏览器入口改为引用 `../vendor/tfjs` 本地依赖（WebGPU 优先、自动回退），并增加本地图片选择；集成版不提供示例图 `assets/dogs.jpg`。
- 分割训练页 `TrainingWeb/train.html?task=segment` 新增「NanoSAM 提示式分割工作台」卡片，可在弹层或新窗口打开。
- WebGPU 设备丢失（`mapAsync` / `Instance` 失效）时自动回退 WebGL/CPU 并重载权重。
- `models/reference` 调试对齐数据未随集成版提供，点击「与 PyTorch 参考对齐」会提示缺少数据；需要时运行 `scripts/export_reference.py` 生成。
4. **NHWC 到 `[C, H*W]` 不能直接 reshape**：超网络点积前必须先 `transpose([0,3,1,2])`，否则通道与空间被混排。
5. **`tf.tidy` 会回收缓存的权重**：`WeightStore` 里预转置的卷积核必须 `tf.keep`，否则首次在 `tf.tidy` 内构建后就被回收，第二次推理报 `reading 'backend' of undefined`。

## 调试

```bash
# 导出编码器各阶段 + 单窗口注意力中间张量（写入 models/reference/dbg*_*.f32，不入库）
<repo>/.venv/Scripts/python.exe scripts/dump_stages.py
# 浏览器里逐阶段对比
node predict.js --stagedebug --no-shot
```

## 许可证

- `nanosam-main` / MobileSAM 为 Apache-2.0，权重文件 `assets/mobile_sam.pt` 源自 MobileSAM，使用时请保留原始版权与 NOTICE。
- 本目录代码同样以 Apache-2.0 发布；不包含仓库里其他工程的素材。
