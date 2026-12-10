// 推理入口：加载 TF.js 模型，输出 NanoDet 风格整图框并绘制结果图
const fs = require('fs');
const path = require('path');
const process = require('process');
const tf = require('@tensorflow/tfjs');
const jpeg = require('jpeg-js');
const { config, ROOT } = require('./config');
const { decodeImage, preprocessImage, mulberry32 } = require('./src/dataset');
const { resultsFromScore } = require('./src/model');
const { fileSystemHandler } = require('./src/io');

function log(...args) {
  console.log(new Date().toISOString(), ...args);
}

function drawResults(decoded, results) {
  const { width, height, data } = decoded;
  for (const result of results) {
    const color = result.class === 1 ? [255, 40, 40] : [40, 200, 60];
    const bx1 = Math.max(0, Math.min(width - 1, Math.round(result.box[0])));
    const by1 = Math.max(0, Math.min(height - 1, Math.round(result.box[1])));
    const bx2 = Math.max(0, Math.min(width - 1, Math.round(result.box[2])));
    const by2 = Math.max(0, Math.min(height - 1, Math.round(result.box[3])));
    const thickness = Math.max(2, Math.round(width / 200));
    const paint = (x, y) => {
      if (x < 0 || y < 0 || x >= width || y >= height) return;
      const i = (y * width + x) * 4;
      data[i] = color[0];
      data[i + 1] = color[1];
      data[i + 2] = color[2];
    };
    for (let x = bx1; x <= bx2; x++) {
      for (let t = 0; t < thickness; t++) {
        paint(x, by1 + t);
        paint(x, by2 - t);
      }
    }
    for (let y = by1; y <= by2; y++) {
      for (let t = 0; t < thickness; t++) {
        paint(bx1 + t, y);
        paint(bx2 - t, y);
      }
    }
    const barHeight = Math.round(height / 16);
    for (let y = by1; y < by1 + barHeight; y++) {
      for (let x = bx1; x < bx1 + width / 3; x++) paint(x, y);
    }
  }
}

async function predictFile(model, imageFile, outputDir) {
  const decoded = decodeImage(imageFile);
  const rgb = preprocessImage(decoded, config.inputSize, null, mulberry32(0));
  const input = tf.tensor4d(rgb, [1, config.inputSize, config.inputSize, 3]);
  const scoreTensor = model.predict(input);
  const score = (await scoreTensor.data())[0];
  input.dispose();
  scoreTensor.dispose();

  const results = resultsFromScore(score, config, decoded.width, decoded.height);
  log(imageFile, '=>', results.map((r) => ({ label: r.label, score: Number(r.score.toFixed(4)) })));

  if (outputDir) {
    drawResults(decoded, results);
    const encoded = jpeg.encode(decoded, 85);
    if (!fs.existsSync(outputDir)) fs.mkdirSync(outputDir, { recursive: true });
    const outFile = path.join(outputDir, path.basename(imageFile));
    fs.writeFileSync(outFile, encoded.data);
    log('结果图已保存:', outFile);
  }
  return results;
}

async function main() {
  log('NanoDet-Plus TF.js 复刻版 - 推理开始');
  await tf.setBackend('cpu');
  await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  log('模型已加载:', config.modelPath);

  const target = process.argv[2];
  if (!target || !fs.existsSync(target)) {
    log('用法: node predict.js <图片文件或目录>');
    process.exitCode = 1;
    return;
  }
  const outputDir = path.join(ROOT, 'samples', 'out');
  const stat = fs.statSync(target);
  if (stat.isDirectory()) {
    const files = fs.readdirSync(target).filter((f) => /\.(jpe?g|png)$/i.test(f));
    let ng = 0;
    let ok = 0;
    for (const file of files) {
      const results = await predictFile(model, path.join(target, file), null);
      if (results[0].label === 'NG') ng++; else ok++;
    }
    log(`批量完成: 共 ${files.length} 张, OK=${ok}, NG=${ng}`);
  } else {
    await predictFile(model, target, outputDir);
  }
}

main().catch((err) => {
  console.error('推理失败:', err);
  process.exitCode = 1;
});
