// TF.js 分类模型（卷积网络），以及 NanoDet 风格的整图检测结果封装
const tf = require('@tensorflow/tfjs');

function buildModel(config) {
  const model = tf.sequential();
  model.add(tf.layers.conv2d({
    inputShape: [config.inputSize, config.inputSize, config.channels],
    filters: 8,
    kernelSize: 3,
    padding: 'same',
    activation: 'relu',
  }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  model.add(tf.layers.conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  model.add(tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.globalAveragePooling2d({ dataFormat: 'channelsLast' }));
  model.add(tf.layers.dense({ units: 16, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
  model.compile({
    optimizer: tf.train.adam(config.learningRate),
    loss: 'binaryCrossentropy',
    metrics: ['accuracy'],
  });
  return model;
}

// 把 sigmoid 分数包装成 nanodet-main 风格的结果对象。
// 图像级分类没有目标框，按用户要求把整张图作为一个框输出。
function resultsFromScore(score, config, width, height) {
  const isNG = score >= 0.5;
  const classIdx = isNG ? 1 : 0;
  const label = config.classNames[classIdx];
  const confidence = isNG ? score : 1 - score;
  return [{
    id: 0,
    strideSize: 1,
    score: confidence,
    class: classIdx,
    label,
    box: [0, 0, width, height],
    boxRaw: [0, 0, 1, 1],
    center: [Math.trunc(width / 2), Math.trunc(height / 2)],
    centerRaw: [0.5, 0.5],
  }];
}

module.exports = { buildModel, resultsFromScore };
