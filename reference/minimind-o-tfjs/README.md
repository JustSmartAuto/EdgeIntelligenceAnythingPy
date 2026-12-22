# MiniMind-O · TensorFlow.js 移植

把 [`../minimind-o-master`](../minimind-o-master)（[MiniMind-O](https://github.com/jingyaogong/minimind-o)，Thinker–Talker 双路径 Omni 模型）的**训练与推理**完整移植到 TensorFlow.js：单权重同时支持文/音/图输入与「文本 + 流式 8 层 Mimi code」输出。

- 参考工程模式：[`../patchcore-tfjs`](../patchcore-tfjs)（CommonJS/UMD，无打包器，Node 编排 + 浏览器 WebGPU/WebGL）
- 结构、参数名、计算顺序与原工程逐行对齐；权重转换脚本直接吃原仓库 `sft_omni_768.pth`
- 本工程**不依赖**原仓库即可运行；原工程只在「转换权重 / 生成对齐黄金张量 / 分词对齐」时被调用

## 移植范围

| 模块 | 原实现 | 本工程 | 说明 |
| --- | --- | --- | --- |
| Thinker 主干 | `model_minimind.py` | `src/model.js` | GQA + RoPE + QK-Norm + RMSNorm + SwiGLU，可选 MoE |
| Talker | `model_omni.py::TalkerModule` | `src/model.js` | 4 层主干 + MTP 音频头（8 codebook 各带 adapter）+ 文本/语音双路投影 + 音色投影 |
| 模态投影 | `MMAudioProjector` / `MMVisionProjector` | `src/model.js::projector` | LayerNorm→Linear→GELU→Linear，`<|audio_pad|>` / `<|image_pad|>` 连续占位符替换 |
| 分词器 | HF `tokenizer.json` | `src/tokenizer.js` | 从 0 实现 ByteLevel BPE + added tokens + MiniMind chat template |
| 数据管线 | `dataset/omni_dataset.py` | `src/data.js` | 9 路输入（8 音频 + 1 文本）、文本/音频双标签、Scheduled Sampling |
| 训练 | `trainer/train_sft_omni.py` | `src/trainer.js` | 双损失 + AdamW + 余弦退火 + 梯度裁剪 + 冻结策略 + 断点续训 |
| 推理 | `stream_generate` | `src/generate.js` | 流式文本 + 8 层音频延迟预测 + KV cache + top-k/top-p/重复惩罚 |
| 浏览器 | `webui/`（Gradio） | `browser/` | 纯前端 Demo，WebGPU 优先，回退 WebGL/CPU |

**外部边界（与原工程一致）**：SenseVoice-Small、SigLIP2、Mimi、CAMPPlus 都是**冻结**编码器/解码器，原工程保存权重时也会剔除 `audio_encoder.*` / `vision_encoder.*`（见 `train_sft_omni.py`）。因此本工程把它们当作外部服务：音频侧传 `audio_emb`（SenseVoice 编码器输出）、视觉侧传 `vision_emb`（SigLIP2 输出）、音色传 `spk_emb`（CAMPPlus 输出），Mimi code → 波形由外部 `MimiModel.decode` 完成。

## 已验证的对齐结果

| 验证 | 命令 | 结果 |
| --- | --- | --- |
| 前向数值（Thinker/Talker 隐状态、文本 logits、8 层音频 logits，含模态注入与 KV cache） | `node test/parity.js` | 29/29 项通过，max\|Δ\| ≤ **7.2e-7** |
| 分词（11 条中英/emoji/特殊 token 样本） | `node test/tokenizer-parity.js` | 11/11 完全一致 |
| 权重存取往返 | `node test/smoke.js` | 重新加载后 logits max\|Δ\| = **0** |
| 端到端训练 | `node test/smoke.js` | 3 步 SFT，loss 52.685 → 48.953，梯度有限、无张量泄漏 |
| 浏览器推理 | `npm run demo` | WebGPU 后端加载 106 张量、流式生成、8 行 codebook 网格渲染正常 |

对齐不是「跑通就行」：`scripts/torch_ref.py` 是从原工程逐段移植的纯 PyTorch 参考实现（去掉 transformers/funasr 依赖、把冻结编码器换成外部特征），`scripts/export_reference.py` 用它导出黄金张量。

## 目录

```
minimind-o-tfjs/
├── config.js                  # 超参默认值（对齐 OmniConfig）+ tiny 预设
├── src/
│   ├── ops.js                 # RMSNorm/LayerNorm/Linear/RoPE/GQA/精确 GELU/交叉熵
│   ├── weights.js             # 参数清单、随机初始化、manifest+bin 存取、浏览器解析
│   ├── model.js               # MiniMindOmni 前向：Thinker + Talker + 投影 + KV cache + MoE
│   ├── tokenizer.js           # ByteLevel BPE + added tokens + chat template
│   ├── data.js                # JSONL -> 9 路输入 / 双标签 / scheduled sampling
│   ├── trainer.js             # 双损失、AdamW、余弦退火、梯度裁剪、冻结
│   ├── generate.js            # 流式生成（文本 + 8 层音频 code）
│   └── common.js              # CLI 参数、后端初始化、路径
├── train.js                   # 训练入口
├── predict.js                 # 推理入口
├── serve-demo.js              # 浏览器 Demo 静态服务
├── browser/                   # demo.html / demo.js / minimind-o.js（构建产物）
├── scripts/
│   ├── convert_weights.py     # PyTorch(.pth) -> manifest.json + weights.bin
│   ├── torch_ref.py           # 纯 PyTorch 参考实现（无 HF 依赖）
│   ├── export_reference.py    # 生成参考权重 + 黄金张量
│   ├── dump_tokenizer_ref.py  # 生成分词黄金结果
│   └── build_browser.js       # 打成浏览器 IIFE 包
├── test/
│   ├── parity.js              # 前向数值对齐
│   ├── tokenizer-parity.js    # 分词对齐
│   └── smoke.js               # 训练/存取/生成/泄漏 端到端冒烟
└── examples/sample.jsonl      # 训练数据示例
```

## 快速开始

```bash
npm install

# 内置示例数据 + tiny 结构，几分钟跑通训练链路
node train.js --builtin --preset tiny --seq-len 64 --epochs 3 --out outputs/demo

# 推理：文本 -> 文本 + 音频 code
node predict.js --model outputs/demo --prompt "介绍一下你自己" --max-new-tokens 64

# 浏览器 Demo（先构建前端包）
node scripts/build_browser.js
node serve-demo.js --model outputs/demo --port 8123
```

训练真实结构（0.1B）：

```bash
node train.js --data data/sft_omni.jsonl --hidden-size 768 --layers 8 \
              --epochs 15 --batch-size 32 --lr 5e-4 --save-interval 500 --out outputs/full
```

> Node 侧默认优先使用 `@tensorflow/tfjs-node`（原生后端），未安装则回退纯 JS 的 `cpu`。纯 JS 后端只有演示/冒烟级别的速度，真实训练请装原生后端或改用浏览器 WebGPU。

## 数据格式

JSONL，每行一条样本：

```json
{
  "messages": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}],
  "audio_codes": [c0, c1, ..., c7, c0, c1, ...],
  "ref_codes":   [ ... ],
  "spk_emb":     [192 维浮点],
  "audio_emb":   [[...], ...],
  "vision_emb":  [[...], ...]
}
```

- `messages`：必填，按 MiniMind chat template 渲染；训练时只对最后一个 assistant 区间计文本损失。
- `audio_codes`：8 层 Mimi code **交错**排列（每 8 个为 1 帧），会额外追加 `<|audio_stop|>` 作为终止目标。
- `ref_codes`：音色克隆参考 code，训练时 50% 概率参与右对齐填充。
- `spk_emb`：说话人向量，触发 `talker.spk_proj` 注入。
- `audio_emb` / `vision_emb`：外部冻结编码器输出，占位符数量决定注入长度。

内置示例（`--builtin`）不需要任何数据文件，用于冒烟与 Demo；文件格式可参考 [`examples/sample.jsonl`](examples/sample.jsonl)。

## 训练细节

与原脚本一一对应：

- **文本损失**：交叉熵，`-100` 忽略；按有效 token 数归一化。
- **音频损失**：8 个 codebook 各算一次交叉熵，`<|audio_stop|>` 权重 ×10，最后对 8 层取均值。
- **总损失**：`text + audio/8 + aux`，MoE 的 router aux loss 系数 5e-4。
- **优化器**：AdamW（`weight_decay=0.01`，β=(0.9,0.999)），余弦退火从 1.0×lr 降到 0.1×lr。
- **梯度裁剪**：全局范数 1.0。
- **冻结策略**：`--mode audio_proj|vision_proj`、`--freeze-backbone all|last1`。
- **Scheduled Sampling**：默认 5%，随机替换音频行/文本行输入（保护 image token 连续段）。
- **断点续训**：`--resume`，权重、AdamW 一阶/二阶矩、epoch/step 全部落盘。
- **MoE**：路由与 aux loss 对齐原实现，但用「全专家稠密计算 + 权重掩码求和」替代 `index_add_`（数学等价，牺牲显存换实现简洁）。

## 推理细节

`src/generate.js::streamGenerate` 是原 `stream_generate` 的逐行移植：

- 首步喂完整 prompt，之后每步只喂 1 个 token，KV cache 复用。
- Thinker 逐 token 出文本；Talker 按 **codebook 延迟** 出音频：第 `c` 层比文本晚 `c` 步，未到就补 `<|audio_pad|>`。
- 文本 `<|im_end|>` 后不再产出文本（补 `enter_token_id=201` 再补 `pad=0`），但音频继续直到 8 层都出现 `code ≥ 2048`。
- 音频采样：温度 0.2、近 3 帧重复惩罚 1.05、top-50。
- `--open-thinking` 时思考阶段不产出音频，`</think>\n\n` 之后才开始。

## 权重转换

```bash
# 从原工程权重（或自己训练的 .pth）导出
python scripts/convert_weights.py --input out/sft_omni_768.pth \
    --outdir models/minimind-3o --config config/omni_768.json
```

转换规则：

- 所有 `nn.Linear` 权重 `[out, in]` → `[in, out]`（TF.js 侧统一 `matMul(x, w)`）
- `nn.Embedding` 保持 `[num_embeddings, dim]`
- RMSNorm / LayerNorm 的 1D 参数不变，标量写成 `[1]`
- 剔除 `lm_head.weight`（与 `embed_tokens` 共享）与 `audio_encoder.*` / `vision_encoder.*`

`--config` 需要给出模型结构（`config.js` 的默认值即 768/8 层，可直接 `--help` 后按需生成 JSON）。

## 与主项目的关系

`reference/` 是只读参考区：本工程默认**不参与**主工作台的运行时与 PyInstaller 打包，与 `patchcore-tfjs` / `yolo26-tfjs` 等同级。

## 已知限制

- 纯 JS `cpu` 后端速度只能满足冒烟；真实训练请用 `tfjs-node` 或浏览器 WebGPU。
- Mimi code 只生成不合成：波形需要外部 Mimi 解码器（24 kHz）。
- SenseVoice / SigLIP2 未移植（原工程同样冻结且不保存），需要外部提供特征。
- MoE 走稠密实现，专家数增大时显存/算力开销线性增长。
- `dropout` 固定为 0（原工程默认也是 0），未实现训练期 dropout。

## 许可证

本目录代码与原工程保持一致的 Apache-2.0 / MIT 边界；MiniMind-O 模型与数据遵循其原始许可，YOLO/Mimi 等第三方组件遵循各自条款。
