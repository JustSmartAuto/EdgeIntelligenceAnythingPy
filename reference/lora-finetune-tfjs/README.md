# LoRA / mLoRA 微调（lora-finetune-tfjs）

把大型基座模型「预训练一次、产线只训练低秩适配器」的范式移植到 TensorFlow.js：基座权重只读，只训练 LoRA 矩阵，训练完可把适配器合并回基座，导出**不含自定义层**的普通 `model.json` + `weights.bin`，直接复用现有推理链路。

参考实现：[../sam3_lora-main](../sam3_lora-main)、[../sam3-detr-lora-main](../sam3-detr-lora-main)（PyTorch）。设计文档见 [docs/LoRA与mLoRA模型微调实施方案.md](../../docs/LoRA与mLoRA模型微调实施方案.md)。

## 能力

| 能力 | 说明 |
| --- | --- |
| `chain` 注入 | 单链 `LayersModel`（Sequential / 单链 Functional），在 `Dense` / `Conv2D` 旁挂低秩分支，可**精确合并** |
| `head` 注入 | 任意结构（分支、残差、多输入）整体冻结，池化特征后接低秩瓶颈 + 分类头 |
| `lora` | 标准 LoRA，A 支持 `uniform` / `kaiming_normal` 两种初始化，支持输入 dropout 与 rsLoRA |
| `dora` | Weight-Decomposed LoRA：可训练幅值 `m`，按列范数分解，合并后等价 |
| `vera` | A/B 冻结随机，仅训练 `d`、`b` 两个缩放向量，参数量最少 |
| `mlora` | 每层 N 个低秩专家 + 输入相关路由，支持 top-k 与负载均衡损失，导出时冻结静态门控 |
| `loraplus` | A/B 分组学习率（B 组 × ratio），双优化器实现 |
| 训练器 | Adam + warmup·cosine + 梯度裁剪 + L2 + 断点续训 + 早停 + 历史 |
| 适配器 | `lora.json` + `adapter.bin`，自描述（variant/rank/alpha/初始化/dropout/目标层/基座指纹/静态门控） |
| 导出 | 合并为普通 TF.js 模型，部署侧零 LoRA 依赖 |
| 数据 | 内置合成数据、PNG 类别目录、通用 bin 数据包 |

变体算法对齐 [../mLoRA-main](../mLoRA-main) 的 `mlora/model/modules/`（LoRA / DoRA / VeRA / LoRA+）与 `kaiming_normal` 初始化。

## 快速开始

```bash
npm install

# chain 模式：内置 tinyCNN 基座 + 合成数据
node train.js --data synthetic --mode chain --rank 16 --alpha 32 --steps 200 --out outputs/cnn

# mLoRA：4 专家、top-2 门控
node train.js --data synthetic --experts 4 --topk 2 --rank 4 --alpha 8 --out outputs/mlora

# 其余变体：DoRA / VeRA / LoRA+ + 输入 dropout
node train.js --data synthetic --variant dora --rank 8 --alpha 16 --out outputs/dora
node train.js --data synthetic --variant vera --rank 8 --d-initial 0.1 --steps 400 --out outputs/vera
node train.js --data synthetic --lr-ratio 8 --lora-dropout 0.1 --out outputs/loraplus

# 任意结构基座：head 模式（分支模型会用 chain 直接报错并提示）
node train.js --model branchnet --data synthetic --mode head --rank 16 --classes 3 --out outputs/head

# 自备基座（TrainingWeb 导出的 model.json 目录）与图片数据
node train.js --model ./base --data ./images --mode head --classes 3 --input-size 64 --out outputs/paint

# 评估 / 合并
node eval.js  --adapter outputs/cnn/adapter --data synthetic
node merge.js --adapter outputs/cnn/adapter --out outputs/cnn/merged
```

输出目录：

```
outputs/cnn/
├── base/               # 基座快照（复现与合并的锚点）
├── adapter/
│   ├── lora.json       # 超参、目标层、基座指纹、静态门控、指标
│   └── adapter.bin     # A/B（及 router）float32 顺序存储
├── merged/             # 合并后的普通模型（model.json + weights.bin）
└── train_config.json   # 训练配置、指标与逐步 history（可被模型卡片复用）
```

## 命令行参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model` | `tinycnn` | `tinycnn` / `branchnet` / 模型目录（含 model.json） |
| `--data` | `synthetic` | `synthetic` / 类别子目录 / `pack.json` |
| `--mode` | 自动 | `chain` / `head`；基座非单链时自动选 `head` |
| `--rank` / `--alpha` | 8 / 16 | 低秩维度与缩放；`scale = alpha/rank` |
| `--variant` | `lora` | `lora` / `dora` / `vera`；`--experts>1` 时自动走 mLoRA |
| `--init` | `uniform` | `uniform`（peft）或 `kaiming_normal`（mLoRA） |
| `--lora-dropout` | 0 | 低秩分支输入 dropout（DoRA 不启用） |
| `--rslora` | false | `scale = alpha/√r` |
| `--d-initial` | 0.1 | VeRA 的 `d` 向量初始值 |
| `--lr-ratio` | 1 | LoRA+：B 组学习率倍率，>1 启用 |
| `--experts` / `--topk` | 1 / 0 | mLoRA 专家数与稀疏门控（0 表示不裁剪） |
| `--targets` | `dense` | 目标层类名小写或层名子串，`all` 表示 Dense+Conv2D |
| `--steps` / `--batch` / `--epochs` | 200 / 8 / 1 | `steps` 为硬上限，样本少时自动多跑几轮 |
| `--lr` / `--min-lr` / `--warmup` | 0.003 / 0.0005 / 0.1 | warmup + cosine |
| `--l2` / `--clip-norm` | 0 / 1 | L2 加在 loss，梯度全局范数裁剪 |
| `--aux-weight` | 0 | mLoRA 负载均衡损失权重 |
| `--save-every` | 50 | 每 N 步写一次适配器 |
| `--resume` | - | 从已有适配器目录续训（不恢复优化器状态） |
| `--merge` | true | 训练结束后是否立即导出合并模型 |
| `--backend` | cpu | `cpu` / `webgl` / `webgpu` |

## 关键实现

- **LoRALinear / LoRAConv2D / MLoRALinear**（[src/lora.js](src/lora.js)）：`tf.layers.Layer` 子类，`addWeight(..., trainable=true)`；A 支持 `U(-1/√in, 1/√in)` 与 `kaiming_normal`（mLoRA），B 置零，因此训练 0 步时与基座输出完全一致。
- **DoRA**：幅值参数化为 `‖W0‖ + Δm`，`Δm` 零初始化；权重空间计算 `W'`，输出 `x·(W'−W0)` 与基座分支相加，合并时直接写回 `W'`。
- **VeRA**：A/B 冻结随机，仅 `d`（初始 `d_initial`）、`b`（初始 0）可训练，无 dropout/scaling。
- **LoRA+**：按变量名把 `lora_B` / `expert{i}_B` 分到独立优化器，其余走主优化器，共享全局梯度裁剪。
- **激活分离**：目标层的 `activation` 被移到 LoRA 相加之后，保证 `W' = W + BA` 合并后数值一致（[src/wrap.js](src/wrap.js)）。
- **Top-k 门控**：`tf.topk` 无梯度，改为在 JS 侧用门控值求 0/1 掩码，路由器权重仍可训练。
- **合并**：`Dense` 用 `W + (BA)ᵀ`；`Conv2D` 把 1×1 增量叠加到卷积核中心 tap（等价于原卷积 + LoCon）；`mLoRA` 用训练集平均门控；`head` 模式把「低秩瓶颈 + 分类头」折叠成单个 `Dense`。
- **纯 JS 模型 IO**：`loadLayersModelFromDir` / `saveLayersModelToDir` 直接读写 `model.json` + `weights.bin`，不依赖 `tfjs-node`。

## 验证

```bash
node test/smoke.js        # 初始等价、收敛、适配器读写、mLoRA 门控
node test/merge-parity.js # chain/head 合并数值一致性、mLoRA 静态门控
```

当前结果（CPU 后端，32×32 合成数据，固定种子可复现）：

| 项 | 结果 |
| --- | --- |
| 初始等价 | LoRA / DoRA / VeRA 与基座输出最大误差均为 `0` |
| chain 训练 | loss 1.10 → 0.30，验证准确率 1.000（rank 16，120 步） |
| mLoRA 训练 | loss 1.107 → 0.711（rank 4、4 专家、top-2，120 步） |
| DoRA / VeRA 训练 | 可收敛（VeRA 仅训练 d/b，需更多步数） |
| LoRA+ | 变量正确分组：2 个 B 组变量使用 10× 学习率 |
| 门控 | 行和为 1，每样本有效专家 2.00 |
| 合并一致性 | lora / dora / vera / head 误差均为 `0`；导出后重新加载误差 `0` |
| 适配器体积 | rank 16、2 个 Dense 目标层约 10 KB |

## 数据格式

- 图片目录：`root/<类别名>/*.png`（纯 JS 解码，非目标尺寸双线性缩放）。
- 通用数据包：`pack.json` + float32 原始文件：

```json
{
  "inputSize": 64,
  "classes": ["ok", "scratch"],
  "samples": [{ "file": "000.bin", "label": 0 }]
}
```

## 限制

- `chain` 模式只支持单链结构；分支/残差模型请用 `head` 模式。
- `GraphModel`（TFHub 冻结图）无法插层，只能 `head` 微调。
- `dora` / `vera` 仅支持 `Dense` 目标层；卷积请用 `lora`。
- DoRA 需要在训练时持有基座权重（幅值分解），因此适配器必须记录基座指纹并在合并时使用同一基座。
- VeRA 只训练 `d`、`b`，收敛明显慢于 LoRA，建议提高步数并适当加大学习率。
- Top-k 门控每步做一次小批量 `dataSync`，batch 很大时会有同步开销。
- 含 LoRA 自定义层的模型只有在注册了同名类时才能加载；对外请使用 `merged/`。
- 浏览器内存与显存有限，高分辨率基座建议 ≤ 256px 微调。
- 本目录是算法移植与验证工程，默认不参与 `build_exe.py` 打包。
