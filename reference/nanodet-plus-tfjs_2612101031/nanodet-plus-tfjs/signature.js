// 模型结构分析（参考 nanodet-main/signature.js）
const fs = require('fs');
const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { fileSystemHandler } = require('./src/io');

async function main() {
  if (!fs.existsSync(config.modelPath)) {
    console.error('模型不存在，请先运行 npm run train');
    process.exitCode = 1;
    return;
  }
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  console.log('模型输入:', model.inputs.map((t) => ({ name: t.name, shape: t.shape })));
  console.log('模型输出:', model.outputs.map((t) => ({ name: t.name, shape: t.shape })));
  model.summary();
}

main().catch((err) => {
  console.error('分析失败:', err);
  process.exitCode = 1;
});
