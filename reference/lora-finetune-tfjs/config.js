// 默认超参：与 reference/sam3_lora-main 的 LoRAConfig 保持一致语义
module.exports = {
  // LoRA
  rank: 8,
  alpha: 16,
  experts: 1,
  topK: 0, // 0 表示不裁剪，使用全部专家
  temperature: 1,
  variant: 'lora', // lora | dora | vera（experts>1 时自动走 mLoRA）
  init: 'uniform', // uniform（peft 默认）| kaiming_normal（mLoRA 默认）
  dropout: 0, // 低秩分支输入 dropout
  rsLora: false, // true 时 scale = alpha/√r
  dInitial: 0.1, // VeRA 的 d 向量初始值
  lrRatio: 1, // LoRA+：B 组学习率倍率，1 表示关闭
  targets: ['dense'], // 目标层类名（小写）或层名子串；'all' 表示所有可注入层
  mode: 'chain', // chain | head

  // 数据
  inputSize: 64,
  classes: 3,

  // 训练
  epochs: 1,
  steps: 200,
  batchSize: 8,
  lr: 0.003,
  minLr: 0.0005,
  warmup: 0.1,
  l2: 0,
  clipNorm: 1,
  auxWeight: 0, // mLoRA 负载均衡损失权重
  valRatio: 0.25,
  saveEvery: 50,
  patience: 0, // 0 表示不早停
  seed: 1,
  backend: 'cpu',
};
