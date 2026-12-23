# @edgeintel/tfjs-ext

面向 EdgeIntelligence 工作台的 TFJS 扩展层，把参考仓库中的算子/算法/工程机制落成可测试的 JavaScript 模块。

## 快速开始

```js
const { ops, algorithms, runtime, onnx, benchmark } = require('./src/tfjs-ext');

const y = ops.siluMul(gate, up);
const ema = new algorithms.ModelEMA(model.trainableWeights.map((w) => w.val));
```

依赖 `@tensorflow/tfjs >= 4.22.0`。本仓库离线开发时无需 `npm install`，测试通过 `TFJS_PATH` 指向已有 tfjs：

```bash
cd src/tfjs-ext
TFJS_PATH=../../reference/patchcore-tfjs/node_modules/@tensorflow/tfjs npm test
# 或
npm run bench
```

## 能力清单

### 1. 微算子（`src/ops/`）

| 模块 | API | 说明 |
| --- | --- | --- |
| `silu-mul.js` | `silu`、`siluMul`、`splitSiluMul` | SwiGLU/SiluAndMul 门控激活 |
| `fused-norm.js` | `layerNorm`、`rmsNorm`、`invertedDropout`、`fusedDropoutAddNorm` | Dropout+Add+LN/RMSNorm 单入口 |
| `fast-norm.js` | `fastNorm`、`fastNorm2d` | 低开销归一化/NHWC 通道归一化 |
| `blur-pool.js` | `blurPool2d` | 二项式低通 + stride 下采样 |
| `regularization.js` | `dropPath`、`layerScale`、`grn` | 小样本训练正则 |
| `reparameterize.js` | `fuseConvBatchNorm`、`fuseConvBranches`、`reparameterizeConv` | Conv+BN/多分支折叠 |

> TFJS 纯 JS 无法直接注册设备端自定义 kernel；这里的“融合”是**图级单入口 + 最少中间张量**。WebGPU 自定义 kernel 可在后续以同名 API 替换。

### 2. 中观算法（`src/algorithms/`）

| 模块 | API | 说明 |
| --- | --- | --- |
| `ema.js` | `ModelEMA` | 权重 EMA、warmup、状态存取 |
| `distillation.js` | `featureLoss`、`distillStep`、`distill` | 无标签特征蒸馏（MSE/L1/Huber） |
| `auto-mask.js` | `generateMasks`、`nms`、`stabilityScore` | 网格点 AMG、IoU/稳定性过滤、box NMS |
| `tracker.js` | `MaskTracker`、`samplePromptPoints` | 跨帧掩码跟踪/提示点传播 |
| `attention.js` | `mathAttention`、`chunkedAttention`、`AttentionScheduler` | SDPA/分块注意力/后端调度与回退 |
| `quantization.js` | `affineQuantize`、`fakeQuantize`、`QuantizationMatrix` | 逐通道 INT8/INT4 模拟与方案选择 |

### 3. 工程机制（`src/runtime/`、`src/export/`、`src/benchmark/`）

| 模块 | API | 说明 |
| --- | --- | --- |
| `capability.js` | `CapabilityMatrix`、`probeCapabilities` | 算子 × 后端能力矩阵与真实探测 |
| `numeric.js` | `assertClose`、`validateNumerical` | 数值校验/算子回归 |
| `backend.js` | `BackendManager`、`pickBackend` | WebGPU→WebGL→CPU 初始化与失败回退 |
| `onnx-dynamic.js` | `makeDynamicAxes`、`samDynamicAxes`、`buildTensorRTProfile` | 动态轴契约与 TensorRT profile |
| `bench.js` | `benchmark`、`benchmarkCases` | warmup/median/p95 基准 |

## 测试

```bash
cd src/tfjs-ext
TFJS_PATH=../../reference/patchcore-tfjs/node_modules/@tensorflow/tfjs npm test
```

测试覆盖：

- 算子数值：SiluMul、LayerNorm/RMSNorm、Dropout+Add+Norm、BlurPool、DropPath/LayerScale/GRN、Conv+BN 折叠。
- 算法：EMA 收敛、蒸馏逼近教师、AMG 过滤/NMS、跨帧跟踪、注意力分块一致性、量化误差、后端调度回退。
- 工程：能力矩阵、探测、后端初始化、动态轴校验、基准统计。

## 设计边界

1. **不复制大模型权重**：蒸馏/EMA/AMG 都是算法骨架，模型与数据由调用方注入。
2. **量化是模拟**：`affineQuantize` 用 float32 模拟权重舍入，用于精度评估；真实 INT8/Q4F16 仍需 ONNX/TensorRT 导出。
3. **ONNX 只生成契约**：TFJS 不直接导出 ONNX；`onnx-dynamic.js` 产出 `dynamic_axes` 与 TensorRT profile，供 Python 导出脚本使用。
4. **注意力后端**：`flash` 目前是 query 分块实现，不是 GPU FlashAttention kernel；在 WebGPU 上可替换为真正的融合 kernel。
5. **AMG/跟踪是模型无关骨架**：`predict` 由 SAM3/NanoSAM/其他提示式分割器注入。

## 推荐接入顺序

1. 训练页接入 `ModelEMA` 与数值校验；
2. SAM3 服务接入 `generateMasks` 与 `MaskTracker`；
3. 推理层接入 `AttentionScheduler`、`QuantizationMatrix`、`onnx.samDynamicAxes`；
4. 最后再评估 WebGPU 自定义融合 kernel 与真正的 INT8 导出。
