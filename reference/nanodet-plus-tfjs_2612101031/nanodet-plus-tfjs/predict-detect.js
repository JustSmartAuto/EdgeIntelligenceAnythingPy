// NanoDet-Plus 检测推理：加载训练好的模型，对测试集做推理 + NMS，绘制框并输出结果图与指标
const fs = require('fs');
const path = require('path');
const process = require('process');
const tf = require('@tensorflow/tfjs');
const jpeg = require('jpeg-js');
const { config, ROOT } = require('./config');
const { decodeImage, mulberry32 } = require('./src/dataset');
const { buildCenterPriors, multiclassNms } = require('./src/detectUtil');
const { fileSystemHandler } = require('./src/io');
// 加载 nanodet.js 会注册 ChannelShuffle/ChannelSplit/FlattenSpatial 等自定义层
const { buildNanoDetPlus } = require('./src/nanodet');

function log(...args) {
  console.log(new Date().toISOString(), ...args);
}

// 预处理：双线性缩放到 inputSize，返回 Float32Array（0..255）
function preprocess(decoded, size) {
  const { width: sw, height: sh, data } = decoded;
  const out = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    const fy = (y + 0.5) * (sh / size) - 0.5;
    const sy0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const sy1 = Math.max(0, Math.min(sh - 1, sy0 + 1));
    const wy = Math.max(0, Math.min(1, fy - sy0));
    for (let x = 0; x < size; x++) {
      const fx = (x + 0.5) * (sw / size) - 0.5;
      const sx0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
      const sx1 = Math.max(0, Math.min(sw - 1, sx0 + 1));
      const wx = Math.max(0, Math.min(1, fx - sx0));
      const i = (y * size + x) * 3;
      for (let c = 0; c < 3; c++) {
        const p00 = data[(sy0 * sw + sx0) * 4 + c];
        const p10 = data[(sy0 * sw + sx1) * 4 + c];
        const p01 = data[(sy1 * sw + sx0) * 4 + c];
        const p11 = data[(sy1 * sw + sx1) * 4 + c];
        const top = p00 * (1 - wx) + p10 * wx;
        const bottom = p01 * (1 - wx) + p11 * wx;
        // 与训练一致：归一化到 [-1,1]
        out[i + c] = ((top * (1 - wy) + bottom * wy) - 128) / 128;
      }
    }
  }
  return out;
}

// 从模型输出 [N, C+4*(regMax+1)] 解码出检测框（像素坐标，相对原图）
function decodePredictions(predTensor, cfg, srcW, srcH) {
  const size = cfg.inputSize;
  const C = cfg.numClasses;
  const regMax = cfg.head.regMax;
  const regCh = 4 * (regMax + 1);
  const N = predTensor.shape[0];
  const priors = buildCenterPriors(cfg);

  return tf.tidy(() => {
    const clsPred = predTensor.slice([0, 0], [N, C]);
    const regPred = predTensor.slice([0, C], [N, regCh]);
    const scores = tf.sigmoid(clsPred); // [N, C]

    const regSoftmax = tf.softmax(regPred.reshape([N, 4, regMax + 1]), 2);
    const project = tf.linspace(0, regMax, regMax + 1).reshape([1, 1, regMax + 1]);
    const disPred = regSoftmax.mul(project).sum(2); // [N,4]
    const priorStride = tf.tensor1d(priors.map((p) => p[2]), 'float32').reshape([N, 1]);
    const disPredScaled = disPred.mul(priorStride);

    const points = tf.tensor2d(priors.map((p) => [p[0], p[1]]), [N, 2], 'float32');
    const x1 = points.slice([0, 0], [N, 1]).sub(disPredScaled.slice([0, 0], [N, 1]));
    const y1 = points.slice([0, 1], [N, 1]).sub(disPredScaled.slice([0, 1], [N, 1]));
    const x2 = points.slice([0, 0], [N, 1]).add(disPredScaled.slice([0, 2], [N, 1]));
    const y2 = points.slice([0, 1], [N, 1]).add(disPredScaled.slice([0, 3], [N, 1]));
    const boxes = tf.concat([x1, y1, x2, y2], 1); // [N,4] 像素坐标(416)

    const sx = srcW / size;
    const sy = srcH / size;
    const scaled = tf.concat([
      boxes.slice([0, 0], [N, 1]).mul(sx),
      boxes.slice([0, 1], [N, 1]).mul(sy),
      boxes.slice([0, 2], [N, 1]).mul(sx),
      boxes.slice([0, 3], [N, 1]).mul(sy),
    ], 1).clipByValue(0, Math.max(srcW, srcH));

    return {
      boxes: scaled.arraySync(),
      scores: scores.arraySync(),
    };
  });
}

const COLORS = [
  [255, 60, 60],   // 护套
  [60, 200, 90],   // 锁舌
  [70, 130, 255],  // D环
  [255, 190, 40],  // 扣公母
];

function drawResults(decoded, results, classNames) {
  const { width, height, data } = decoded;
  const scale = Math.max(1, Math.round(width / 900));
  for (const r of results) {
    const color = COLORS[r.label % COLORS.length];
    const bx1 = Math.max(0, Math.min(width - 1, Math.round(r.box[0])));
    const by1 = Math.max(0, Math.min(height - 1, Math.round(r.box[1])));
    const bx2 = Math.max(0, Math.min(width - 1, Math.round(r.box[2])));
    const by2 = Math.max(0, Math.min(height - 1, Math.round(r.box[3])));
    const thickness = Math.max(3, Math.round(width / 220));
    const paint = (x, y) => {
      if (x < 0 || y < 0 || x >= width || y >= height) return;
      const i = (y * width + x) * 4;
      data[i] = color[0];
      data[i + 1] = color[1];
      data[i + 2] = color[2];
    };
    for (let x = bx1; x <= bx2; x++) {
      for (let t = 0; t < thickness; t++) { paint(x, by1 + t); paint(x, by2 - t); }
    }
    for (let y = by1; y <= by2; y++) {
      for (let t = 0; t < thickness; t++) { paint(bx1 + t, y); paint(bx2 - t, y); }
    }
    // 标签条
    const label = `${classNames[r.label]} ${(r.score * 100).toFixed(1)}%`;
    const barH = Math.round(28 * scale);
    for (let y = Math.max(0, by1 - barH); y < by1; y++) {
      for (let x = bx1; x < Math.min(width, bx1 + label.length * 12 * scale); x++) paint(x, y);
    }
  }
}

function iou(a, b) {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function readGt(labelPath) {
  if (!fs.existsSync(labelPath)) return [];
  const out = [];
  for (const line of fs.readFileSync(labelPath, 'utf-8').split('\n')) {
    const p = line.trim().split(/\s+/);
    if (p.length < 5) continue;
    const cls = Number(p[0]);
    const cx = Number(p[1]);
    const cy = Number(p[2]);
    const w = Number(p[3]);
    const h = Number(p[4]);
    out.push({ label: cls, box: [(cx - w / 2), (cy - h / 2), (cx + w / 2), (cy + h / 2)] });
  }
  return out;
}

async function main() {
  const modelPath = process.argv[2] || config.modelPath;
  const imageDir = process.argv[3] || config.testDir;
  const labelDir = path.join(config.datasetDir, 'labels', 'test');
  const outputDir = path.join(ROOT, 'samples', 'detect_out');

  log('NanoDet-Plus 检测推理开始');
  await tf.setBackend('cpu');
  await tf.ready();

  let model;
  try {
    model = await tf.loadLayersModel(fileSystemHandler(modelPath));
    log('已加载训练模型:', modelPath);
  } catch (e) {
    log('加载训练模型失败，改用结构重建:', e.message);
    const built = buildNanoDetPlus(config, { forTraining: false });
    model = built.model;
    const buf = fs.readFileSync(path.join(path.dirname(modelPath), 'weights.bin'));
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    const w = tf.io.decodeWeights(ab, model.weights.map((x) => x.originalName || x.name));
    model.setWeights(Object.values(w));
  }

  const files = fs.readdirSync(imageDir).filter((f) => /\.(jpe?g|png)$/i.test(f)).sort();
  if (files.length === 0) { log('无图片:', imageDir); return; }
  if (!fs.existsSync(outputDir)) fs.mkdirSync(outputDir, { recursive: true });

  const priors = buildCenterPriors(config);
  let totalGt = 0;
  let totalDet = 0;
  let totalHit = 0;
  const perClass = config.classNames.map(() => ({ gt: 0, det: 0, hit: 0 }));

  for (const file of files) {
    const imagePath = path.join(imageDir, file);
    const decoded = decodeImage(imagePath);
    const input = preprocess(decoded, config.inputSize);
    const xt = tf.tensor4d(input, [1, config.inputSize, config.inputSize, 3]);
    const pred = model.predict(xt);
    // 模型有 2 个输出（主 head + aux head），pred 可能为 Tensor 数组，取主分支
    const predArr = Array.isArray(pred) ? pred[0] : pred;
    const N = priors.length;
    const main = predArr.rank === 3 ? predArr.slice([0, 0, 0], [1, N, 36]).reshape([N, 36]) : predArr;
    const { boxes, scores } = decodePredictions(main, config, decoded.width, decoded.height);
    xt.dispose();
    main.dispose();

    // 每类分数阈值：类3（扣公母）小目标分数天花板约 0.26，用低阈值；其余类用 scoreThr
    const perClassThr = config.classScoreThr || {};
    const results = [];
    for (let c = 0; c < config.numClasses; c++) {
      const thr = perClassThr[c] != null ? perClassThr[c] : config.scoreThr;
      // 把第 c 通道投影为单类分数，复用 multiclassNms 的单通道逻辑
      const scoresC = scores.map((sArr) => [sArr[c]]);
      const rc = multiclassNms(boxes, scoresC, 1, thr, config.nmsIouThr, config.maxResults);
      for (const r of rc) { r.label = c; results.push(r); }
    }
    results.sort((a, b) => b.score - a.score);
    log(`${file}: 检出 ${results.length} 个 [${results.map((r) => `${config.classNames[r.label]}:${r.score.toFixed(2)}`).join(', ')}]`);

    drawResults(decoded, results, config.classNames);
    const encoded = jpeg.encode(decoded, 90);
    fs.writeFileSync(path.join(outputDir, file), encoded.data);

    // 与 GT 对比（GT 为归一化坐标，转像素）
    const stem = path.basename(file, path.extname(file));
    const gt = readGt(path.join(labelDir, stem + '.txt')).map((g) => ({
      label: g.label,
      box: [g.box[0] * decoded.width, g.box[1] * decoded.height, g.box[2] * decoded.width, g.box[3] * decoded.height],
    }));
    totalGt += gt.length;
    totalDet += results.length;
    for (const g of gt) perClass[g.label].gt++;
    for (const r of results) {
      perClass[r.label].det++;
      const hit = gt.some((g) => g.label === r.label && iou(g.box, r.box) >= 0.5);
      if (hit) { totalHit++; perClass[r.label].hit++; }
    }
  }

  const precision = totalDet > 0 ? totalHit / totalDet : 0;
  const recall = totalGt > 0 ? totalHit / totalGt : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  log('\n===== 测试集检测结果 =====');
  log(`图片数: ${files.length}, GT 框数: ${totalGt}, 检出框数: ${totalDet}`);
  log(`IoU>=0.5 命中: ${totalHit}, Precision=${(precision * 100).toFixed(1)}%, Recall=${(recall * 100).toFixed(1)}%, F1=${(f1 * 100).toFixed(1)}%`);
  log('各类别:');
  config.classNames.forEach((name, i) => {
    const c = perClass[i];
    log(`  ${name}: GT=${c.gt} 检出=${c.det} 命中=${c.hit}`);
  });
  log('结果图目录:', outputDir);
}

main().catch((err) => {
  console.error('推理失败:', err);
  process.exitCode = 1;
});
