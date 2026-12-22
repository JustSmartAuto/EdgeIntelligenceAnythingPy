// 默认超参：与 reference/sam3_lora-main 的 LoRAConfig 保持一致语义
module.exports = {
  // LoRA
  rank: 8,
  alpha: 16,
  experts: 1,
  topK: 0, // 0 表示不裁剪，使用全部专家
  temperature: 1,
  dropout: 0,
  targets: ['dense'], // 目标层类名（小写）或层名子串；'all' 表示所有可注入层
  mode: 'chain', // chain | head

  // 数据
  inputSize: 64,
  classes: 3,

  // 训练
  epochs: 1,
  steps: 200,
  batchSize: 8,
  lr: 0.01,
  minLr: 0.0005,
  warmup: 0.1,
  l2: 1e-4,
  clipNorm: 1,
  auxWeight: 0, // mLoRA 负载均衡损失权重
  valRatio: 0.25,
  saveEvery: 50,
  patience: 0, // 0 表示不早停
  seed: 1,
  backend: 'cpu',
};
