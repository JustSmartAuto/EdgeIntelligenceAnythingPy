// 检查 train-browser.js 中 batch 维度的处理：batch=4 时 loss 只取样本 0
const fs = require('fs');
const s = fs.readFileSync('browser/train-browser.js','utf8');
// 找到 variableGrads 调用
const i = s.indexOf('tf.variableGrads');
console.log(s.slice(i-200, i+400));
