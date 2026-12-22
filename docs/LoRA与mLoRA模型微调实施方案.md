# LoRA / mLoRA 模型微调实施方案（TF.js）

> 目标：把「大型基座模型预训练一次 + 产线只训练低秩适配器」的 LoRA 范式搬到浏览器 / 离线产线环境，形成 `基座模型 → LoRA 微调 → 合并导出 → 推理` 的完整闭环。
> 参考实现：[reference/sam3_lora-main](../reference/sam3_lora-main)、[reference/sam3-detr-lora-main](../reference/sam3-detr-lora-main)（PyTorch）。
> 落地代码：[reference/lora-finetune-tfjs](../reference/lora-finetune-tfjs)。

---

## 1. 背景与目标

### 现状

项目已经把「标注 → 训练 → 推理」做成了离线闭环，训练侧集中在 `TrainingWeb/`（TF.js）与 `reference/*-tfjs`：

- 分类：轻量 CNN、ViT（[TrainingWeb/js/model-vit.js](../TrainingWeb/js/model-vit.js)）；
- 定位：网格 CNN、NanoDet-Plus、YOLO26；
- 分割：U-Net-lite、NanoSAM；
- 异常检测：PatchCore（[reference/patchcore-tfjs](../reference/patchcore-tfjs)）。

这些模型的共同问题是：**每个产线/每个工位都要从头训练一个完整模型**。基座模型越来越大（ViT、YOLO26、SAM3），而产线可用的样本往往只有几十张，全量微调既费时又容易过拟合，模型文件也无法在多个工位之间复用。

### 目标

1. 在 TF.js 中实现完整的 LoRA / mLoRA 训练与导出能力，可对**任意** TF.js `LayersModel` 做低秩微调。
2. 基座权重只读、只训练低秩矩阵；产线微调产物只有几百 KB，可快速下发与回滚。
3. 支持把适配器**合并回基座**，导出为不含自定义层的普通 `model.json` + `weights.bin`，可被现有推理服务（`src/edgeintel_dataset_service/spaces.py`）直接加载。
4. 支持同一基座挂多个适配器（多工位 / 多配方），推理时按需选择或合并。

### 非目标

- 不在 TF.js 里复刻 SAM3 / DETR 的完整前向（算力与显存都不现实）；这两份参考工程只用于**确认 LoRA 的注入位置、超参与合并语义**。
- 不实现分布式训练，也不追求与 PyTorch 逐位数值一致。

---

## 2. 参考资料分析

| 维度 | sam3_lora-main | sam3-detr-lora-main |
| --- | --- | --- |
| LoRA 数学 | `W' = W + (B·A)·α/r`，B 零初始化、A `kaiming_uniform_(a=√5)` | 同左，`lora_rank=8`、`lora_alpha=16`、`lora_dropout=0.05` |
| 注入对象 | `q_proj/k_proj/v_proj/out_proj/qkv/proj/fc1/fc2/c_fc/c_proj/linear1/linear2`，按模块 basename 匹配 | 注意力投影 + FFN，`decoder_only` / `attn_only` 可裁剪 |
| 冻结策略 | 被包裹的 `nn.Linear` 全部 `requires_grad=False`，只训练 A/B | 除 LoRA 外冻结骨干，按需放开 dot-score / seg-head |
| 合并 | `merge_weights()` 返回 `W + B·A·α/r` | `save_lora_state()` 保存 A/B + 超参元数据 |
| 训练入口 | `train_sam3_lora.py` / `src/train/train_lora.py` | `sam3_detr_exp/train_detr_lora.py`（Lightning，AdamW，wd=1e-2） |
| 配置 | YAML：`lora.rank/alpha/dropout/target_modules`、`lr`、`batch_size` | CLI/Lightning：`resolution`、`mask_weight`、`loss_mode` |

| 参考工程 | 覆盖内容 |
| --- | --- |
| `sam3_lora-main` | 按 `target_modules` 注入、`α/r` 缩放、A `kaiming_uniform`、B 置零、`merge_weights` |
| `sam3-detr-lora-main` | DETR 注意力/FFN 目标层裁剪、`lora_dropout`、适配器状态字典 |
| `mLoRA-main` | LoRA / DoRA / VeRA / LoRA+ 四种适配器、`kaiming_normal` 初始化、输入 dropout、`loraplus` 分组学习率、多任务混合路由 |

### 可直接沿用的结论

1. **缩放因子固定为 `alpha/rank`**，B 置零保证训练起始时模型输出与基座完全一致（LoRA 的关键性质，也便于灰度上线）。
2. **按层名注入**，而不是"注入所有层"；默认只覆盖注意力投影与 FFN，避免破坏基座的通用特征。
3. **适配器必须是自描述文件**：A/B 张量 + `rank/alpha/target_modules/基座指纹`，否则无法在产线复现。
4. **合并是导出主路径**，不是可选优化：合并后是普通权重，部署侧不需要任何 LoRA 代码。

### 需要自行设计：mLoRA

两份参考工程都只有单一 LoRA。产线的真实情况是「一个基座 + 多个工位/多个缺陷族」，单一低秩矩阵容易互相干扰。本方案引入 mLoRA（Mixture of LoRA）：

- 每个目标层挂 `N` 个低秩专家 `{A_i, B_i}`；
- 路由器 `g = softmax(x·W_r + b_r)` 按样本生成权重，可 `top-k` 稀疏；
- 输出 `Δ = Σ_i g_i · (B_i A_i) α/r`；
- 训练时可选 Switch 式负载均衡损失，防止专家坍缩到单一路由；
- 导出时把训练集上的平均门控 `ḡ` 冻结为**静态门控**，从而仍可合并成单个权重矩阵（精度略降，但部署零成本）。

---

## 3. 总体架构

```text
┌──────────────────────────────────────────────────────────────┐
│ 基座模型（只读）                                              │
│  base/model.json + weights.bin （TrainingWeb 导出 / 预训练）  │
└──────────────────────────────────────────────────────────────┘
              │  冻结
              ▼
┌──────────────────────────────────────────────────────────────┐
│ 适配器注入（src/wrap.js）                                     │
│  chain：逐层插入 LoRALinear / LoRAConv2D / MLoRALinear        │
│  head ：冻结整图，只在池化特征后接低秩瓶颈头                    │
└──────────────────────────────────────────────────────────────┘
              │
              ▼
┌──────────────────────────────────────────────────────────────┐
│ 训练器（src/trainer.js）                                      │
│  Adam + warmup·cosine + L2 + 梯度裁剪 + 断点 + 早停            │
│  只更新 LoRA 变量；基座变量不进梯度                            │
└──────────────────────────────────────────────────────────────┘
              │
              ├── adapter/lora.json + adapter.bin   （可下发、可叠加）
              ▼
┌──────────────────────────────────────────────────────────────┐
│ 合并导出（src/adapter.js / merge.js）                          │
│  W' = W + Σ ḡ_i (B_i A_i) α/r  → 普通 model.json + weights.bin │
└──────────────────────────────────────────────────────────────┘
              │
              ▼
   推理 Space / MQTT / PyInstaller 打包（现有链路，无需改动）
```

### 模块划分

| 文件 | 职责 |
| --- | --- |
| `src/common.js` | TF.js 后端选择、参数解析、JSON/二进制读写、PNG 解码、随机数 |
| `src/lora.js` | `LoRALinear` / `LoRAConv2D` / `MLoRALinear` 自定义层，初始化与门控 |
| `src/wrap.js` | 把 `LayersModel` 重建为适配器模型（chain / head 两种模式） |
| `src/adapter.js` | 适配器序列化、静态门控、合并导出为普通模型 |
| `src/trainer.js` | 微调循环、评估、断点、早停、历史记录 |
| `src/data.js` | 合成数据集、PNG 类别目录、bin 数据包、划分与批处理 |
| `src/models.js` | 演示用 `tinyCNN` / `branchNet`，以及从目录加载基座模型 |
| `train.js` / `eval.js` / `merge.js` | 命令行入口 |
| `test/smoke.js` / `test/merge-parity.js` | 训练收敛冒烟、合并数值一致性验证 |

---

## 4. 关键设计

### 4.1 LoRA 层

对 `Dense` 目标层：

```text
u = x · Aᵀ          A: [r, in]，初始 ~ U(-1/√in, 1/√in)
Δ = u · Bᵀ · α/r    B: [out, r]，初始 0
y = activation( base(x) + Δ )
```

对 `Conv2D` 目标层使用 1×1 降维/升维（LoCon）：`A: [1,1,Cin,r]`、`B: [1,1,r,Cout]`，语义与 Dense 版一致。

实现要点：

- 用 `tf.layers.Layer` 子类 + `addWeight(..., trainable=true)`，权重随模型序列化；
- 基座层统一设 `trainable:false`，训练变量只来自 `model.trainableWeights`；
- **激活必须分离**：把基座层的 `activation` 改为 `linear`，LoRA 相加后再单独接 `Activation`，否则合并后数值不一致（`W'+b` 无法再分离激活）。

### 4.2 LoRA 家族变体（对齐 mLoRA-main）

`reference/mLoRA-main` 的 `mlora/model/modules/` 提供四类适配器，本方案在 TF.js 侧逐一补齐：

| 变体 | 公式 | 可训练参数 | 合并方式 | TF.js 实现 |
| --- | --- | --- | --- | --- |
| `lora` | `Δ = (x·Aᵀ·Bᵀ)·α/r` | A、B | `W0 + (BA)ᵀ` | `LoRALinear` |
| `dora` | `W' = m ⊙ (W0 + BA·s)/‖W0 + BA·s‖_col` | A、B、Δm | 直接写入 `W'` | `LoRALinear`（需要基座权重） |
| `vera` | `Δ = diag(b)·B·diag(d)·A` | d、b | `W0 + Δᵀ` | `LoRALinear`（A/B 冻结随机） |
| `loraplus` | 同 lora，B 组学习率 × ratio | A、B | 同 lora | `trainer.js` 双优化器 |
| `mlora` | `Δ = Σ g_i·(B_i A_i)α/r` | 全部专家 + router | 静态门控 `ḡ` | `MLoRALinear` |

其余补齐项：

- **A 初始化**：`uniform`（peft 默认 `U(-1/√in, 1/√in)`）与 `kaiming_normal`（mLoRA 默认，`a=√5` → `std=1/√(3·fan_in)`）可切换；B 始终为零，保证初始 `Δ≡0`。
- **LoRA dropout**：作用于低秩分支输入（与 mLoRA/peft 一致），推理时自动关闭；DoRA 为保证可精确合并不启用 dropout。
- **rsLoRA**：`scale = α/√r`，秩较大时更稳定。
- **DoRA 幅值参数化**：幅值写成 `m = ‖W0‖_col + Δm`（`Δm` 零初始化），从而初始 `W' = W0`，不需要在 `build()` 阶段回写权重。
- **VeRA**：A/B 随机初始化后冻结，只训练 `d`（初始 `d_initial`）与 `b`（初始 0）；参数量最少但收敛更慢，需要更多步数。

### 4.3 注入模式

| 模式 | 适用 | 说明 |
| --- | --- | --- |
| `chain` | Sequential / 单链 Functional | 逐层重建，目标层旁挂 LoRA，其余层原样复制权重并冻结。可以**精确合并**。 |
| `head` | 任意结构（含分支、残差、多输入） | 基座整体冻结，池化特征后接「低秩瓶颈 + 分类头」。不能合并进基座，但导出的是普通模型。 |

`chain` 模式的前置检查：每个层只有一个入边、且入边只有一个上层；检测失败时给出明确报错并提示改用 `head`。

### 4.3 mLoRA

```text
g = softmax((x · W_r + b_r) / τ)        # [B, N]
Δ = Σ_i g_i · (x · A_iᵀ · B_iᵀ) · α/r
L_aux = N · Σ_i (mean_b(g_i) − 1/N)²     # 可选，权重默认 0
```

- `top-k`：只保留 k 个最大门控并重新归一化，减少分支计算；
- 导出：`ḡ` 为训练集平均门控，`W' = W + Σ_i ḡ_i · (B_i A_i) α/r`；
- 适配器内记录 `experts / topK / gates`，保证合并与复现一致。

### 4.4 适配器格式

`lora.json`（自描述、可人工审阅）：

```json
{
  "format": "lora-tfjs.v1",
  "mode": "chain",
  "task": "classify",
  "inputSize": 64,
  "classes": ["ok", "scratch", "bent"],
  "rank": 8,
  "alpha": 16,
  "scale": 2,
  "experts": 1,
  "topK": 1,
  "targets": ["dense"],
  "base": { "dir": "base", "inputShape": [64, 64, 3], "fingerprint": "sha256:…" },
  "layers": [
    {
      "name": "dense_1",
      "type": "dense",
      "inDim": 32,
      "outDim": 64,
      "a": { "offset": 0, "length": 512, "shape": [8, 64] },
      "b": { "offset": 2048, "length": 512, "shape": [64, 8] }
    }
  ],
  "metrics": { "valAcc": 0.97, "loss": 0.08, "steps": 400, "seconds": 36 }
}
```

`adapter.bin`：按 `offset` 顺序紧密排列的 float32 小端数据（A、B、以及 mLoRA 的 router）。

### 4.5 训练器

- 优化器：`tf.train.adam`，学习率按 `warmup + cosine` 逐步设置（`optimizer.learningRate = lr_t`）；
- 正则：L2 直接加到 loss（默认 `1e-4`），不去动基座权重；
- 梯度：`tf.variableGrads`，只对 LoRA 变量求导；全局范数裁剪（默认 1.0）；
- 断点：每 `saveEvery` 步写 `checkpoint/lora.json` + `adapter.bin` + `state.json`；`--resume` 续训；
- 早停：验证指标连续 `patience` 轮不提升则停止，并回滚到最佳适配器；
- 历史：`history[]`（step/loss/acc/valLoss/valAcc/lr）写入 `train_config.json`，可被模型卡片复用。

### 4.6 数据

| 来源 | 说明 |
| --- | --- |
| `--data synthetic` | 内置合成纹理数据集，离线可跑，用于冒烟与算法验证 |
| `--data <dir>` | 类别子目录 + PNG（Node 侧纯 JS 解码，无需 tfjs-node）；非目标尺寸做双线性缩放 |
| `--data <file.bin.json>` | 通用数据包：`{inputSize, classes, samples:[{file,shape,label}]}` + 原始 float32 |

主工作台已有的 X-AnyLabeling 导出，可由 `TrainingWeb` 侧直接喂给浏览器版同一套模块（`src/*.js` 均为 UMD）。

### 4.7 产线部署

1. **基座只读**：`base/` 由实验室预训练产出，工程现场不修改。
2. **适配器下发**：`adapter/` 只有几十~几百 KB，可随配方一起通过 MQTT / 文件下发。
3. **合并导出**：现场或实验室执行 `node merge.js`，得到普通 TF.js 模型，直接放进 `data/spaces/<id>/model/`，由现有 `spaces.py` 加载推理。
4. **多工位**：同一基座可并存多个适配器；推理侧按 Space 选择，或在合并时按 `ḡ` 叠加（支持 `--adapters a,b`）。

---

## 5. 命令行用法

```bash
cd reference/lora-finetune-tfjs
npm install

# 1) 合成数据 + 内置基座，chain 模式 LoRA 微调
node train.js --model tinycnn --data synthetic --mode chain \
  --rank 8 --alpha 16 --steps 200 --batch 8 --lr 0.01 --out outputs/lora-cnn

# 2) mLoRA：4 专家、top-2 门控
node train.js --model tinycnn --data synthetic --mode chain \
  --experts 4 --topk 2 --rank 4 --alpha 8 --steps 200 --out outputs/mlora-cnn

# 2b) 其余变体：DoRA / VeRA / LoRA+（B 组 8 倍学习率）+ 输入 dropout
node train.js --data synthetic --variant dora --rank 8 --alpha 16 --steps 200 --out outputs/dora
node train.js --data synthetic --variant vera --rank 8 --d-initial 0.1 --steps 400 --out outputs/vera
node train.js --data synthetic --lr-ratio 8 --lora-dropout 0.1 --steps 200 --out outputs/loraplus

# 3) 任意结构基座：head 模式
node train.js --model base/model.json --data ./images --mode head \
  --rank 16 --classes 3 --input-size 64 --out outputs/lora-head

# 4) 评估适配器
node eval.js --base base --adapter outputs/lora-cnn --data ./images

# 5) 合并导出普通模型
node merge.js --base base --adapter outputs/lora-cnn --out outputs/merged
```

---

## 6. 验证与验收

| 项 | 方法 | 通过标准 |
| --- | --- | --- |
| 训练收敛 | `node test/smoke.js` | 20 步内 loss 下降 > 30%，验证准确率 ≥ 0.8（合成数据） |
| 合并一致性 | `node test/merge-parity.js` | 合并前后预测最大绝对误差 < 1e-3 |
| 初始等价 | 同上 | 训练 0 步时 LoRA 模型与基座输出完全一致（B=0） |
| mLoRA 门控 | `node test/smoke.js` | 门控和为 1，top-k 生效，专家不全部坍缩 |
| 适配器热加载 | `node eval.js` | 与训练结束时 valAcc 一致 |
| 变量隔离 | 训练日志 | 可训练变量数 = LoRA 参数量；基座变量不在其中 |

资源预算（CPU 后端，64×64、3 类、batch 8）：

- `tinycnn` + rank 8：可训练参数约 1.6k，单步 < 40 ms；
- `tinyViT` 级基座 + rank 4：可训练参数 < 20k，单步 < 300 ms；
- 适配器体积 ≈ 参数量 × 4 B，通常 < 500 KB。

---

## 7. 与主工程集成

| 步骤 | 落点 |
| --- | --- |
| 训练入口 | `TrainingWeb` 训练页新增「LoRA 微调」卡片，复用本目录 UMD 模块 |
| 基座管理 | `data/spaces/` 或新增 `data/base_models/`，模型卡片记录基座指纹 |
| 适配器管理 | 适配器作为独立产物出现在「模型管理器」，可下载 / 删除 / 合并 |
| 推理 | 合并后的普通模型直接走现有 Space 推理；未合并时由 `spaces.py` 加载 LoRA 元数据再合并一次 |
| 打包 | 本目录不参与 `build_exe.py`；若要在桌面端使用，需显式加入打包清单 |

---

## 8. 风险与限制

1. **TF.js 只有 LayersModel 可微调**：`GraphModel`（TFHub / 冻结图）无法插层，只能走 `head` 模式做特征级微调。
2. **自定义层落盘**：含 `LoRALinear` 的模型只有在注册了同名类时才能加载；因此对外一律导出**合并后的普通模型**。
3. **浏览器内存**：基座 + 双份低秩矩阵在高分辨率下仍可能触发 WebGPU 显存告警（参考 PatchCore 1024px 实测 ~1.2 GB），建议微调分辨率 ≤ 256。
4. **mLoRA 合并是近似的**：静态门控丢失了样本相关性，指标通常比在线门控低 0.5~2 个点，需要现场评估是否接受。
5. **精度差异**：TF.js 无 cuBLAS 等价实现，与 PyTorch 端只能做趋势对齐，不做逐位对比。
6. **许可证**：SAM3 / DETR 相关代码与权重遵循各自许可（SAM License / Apache-2.0），本目录只借鉴算法思路，不复制其模型权重。

---

## 9. 分阶段实施

| 阶段 | 内容 | 产出 |
| --- | --- | --- |
| P1（本次） | LoRA / DoRA / VeRA / LoRA+ / mLoRA 核心层、chain/head 注入、训练器、适配器格式、合并导出、冒烟与一致性测试 | `reference/lora-finetune-tfjs` 完整可运行代码 |
| P2 | 接入 `TrainingWeb`，增加「LoRA 微调」页签；基座/适配器列表 | 浏览器端可用 |
| P3 | 适配器下发与热切换（MQTT 命令 + Space 重载），多工位灰度 | 产线闭环 |
| P4 | 与 PatchCore / YOLO26 基座联动，沉淀「基座 + 适配器」模型卡片 | 统一模型资产 |

### P1 验收命令

```bash
node test/smoke.js && node test/merge-parity.js
```
