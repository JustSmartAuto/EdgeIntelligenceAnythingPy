// 浏览器端 NanoDet-Plus 检测训练（WebGPU 后端）
// 由 train-webgpu.js 通过 Puppeteer 驱动；加载图片 + YOLO 标签，
// 在浏览器内完成 assigner（JS 侧）+ QFL/DFL/GIoU 损失（TF.js 可微）。
/* global tf */

const P = {
  cfg: null,
  priors: null,
  train: [],
  val: [],
  imageCache: new Map(),
};

function mulberry32(seed) {
  let t = seed >>> 0;
  return function rng() {
    t += 0x6d2b79f5;
    let r = t;
    r = Math.imul(r ^ (r >>> 15), r | 1);
    r ^= r + Math.imul(r ^ (r >>> 7), r | 61);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

// 对齐 Python NanoDet-Plus 的 gen_priors：中心在 (x+0.5)*stride，先验框尺寸 = stride
// priors[i] = [center_x, center_y, stride, stride]
function buildCenterPriors(cfg) {
  const size = cfg.inputSize;
  const priors = [];
  for (const stride of cfg.head.strides) {
    const n = Math.ceil(size / stride);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) priors.push([(x + 0.5) * stride, (y + 0.5) * stride, stride, stride]);
    }
  }
  return priors;
}

// ---------- 图像解码 ----------
async function loadRaw(item) {
  if (P.imageCache.has(item.id)) return P.imageCache.get(item.id);
  const resp = await fetch(item.url);
  if (!resp.ok) throw new Error(`图片请求失败 ${item.url} -> ${resp.status}`);
  const blob = await resp.blob();
  if (!blob.type || blob.size === 0) throw new Error(`图片为空 ${item.url} type=${blob.type} size=${blob.size}`);
  const bmp = await createImageBitmap(blob);
  const canvas = document.createElement('canvas');
  canvas.width = P.cfg.inputSize;
  canvas.height = P.cfg.inputSize;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, P.cfg.inputSize, P.cfg.inputSize);
  const rgba = ctx.getImageData(0, 0, P.cfg.inputSize, P.cfg.inputSize).data;
  const rgb = new Float32Array(P.cfg.inputSize * P.cfg.inputSize * 3);
  // 归一化到 [-1,1]：避免 0..255 输入导致 BN 前激活爆炸（conv1 输出曾达 ±217）
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = (rgba[i] - 128) / 128;
    rgb[j + 1] = (rgba[i + 1] - 128) / 128;
    rgb[j + 2] = (rgba[i + 2] - 128) / 128;
  }
  if (bmp.close) bmp.close();
  P.imageCache.set(item.id, rgb);
  return rgb;
}

// 翻转/亮度/对比度增强（缩放已在 canvas 完成）
function augmentRaw(raw, size, augment, rng) {
  const out = new Float32Array(raw.length);
  const flipH = !!(augment && augment.horizontalFlip && rng() < 0.5);
  const flipV = !!(augment && augment.verticalFlip && rng() < 0.5);
  let brightness = 1;
  let contrast = 1;
  if (augment) {
    if (augment.brightness > 0) brightness = 1 + (rng() * 2 - 1) * augment.brightness;
    if (augment.contrast && augment.contrast[1] > augment.contrast[0]) {
      contrast = augment.contrast[0] + rng() * (augment.contrast[1] - augment.contrast[0]);
    }
  }
  // 输入已是归一化 [-1,1]（loadRaw），增强须在同一尺度进行，
  // 否则 clamp(0,255) 会把 [-1,1] 的暗部全部压成 0，训练输入与推理分布严重不符。
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const tx = flipH ? size - 1 - x : x;
      const ty = flipV ? size - 1 - y : y;
      const si = (y * size + x) * 3;
      const di = (ty * size + tx) * 3;
      for (let c = 0; c < 3; c++) {
        let v = raw[si + c];
        v = (v - 1.0) * contrast + 1.0; // 对比度围绕均值 1（即灰度 0.5 -> 0）
        v *= brightness;
        out[di + c] = Math.max(-1, Math.min(1, v));
      }
    }
  }
  return { data: out, flipH, flipV };
}

// ---------- 目标分配（与 Node 侧一致） ----------
function computeIoU(a, b) {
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

// 静态分配（先验框 IoU 近似），返回 batch 维度
// 尺度感知：GT 只分配给「该层 stride 能覆盖目标」的层，避免大目标被分到小 stride 层
// 导致 distTarget/stride 超过 regMax 被截断（这是回归学不到、框覆盖全图的根因）。
function assignTargets(priors, gtsList, cfg) {
  const N = priors.length;
  const C = cfg.numClasses;
  const topk = cfg.topk;
  const iouFactor = cfg.iouFactor;
  const regMax = cfg.regMax;
  const B = gtsList.length;
  const labels = new Int32Array(B * N).fill(C);
  const iouScores = new Float32Array(B * N);
  const bboxTargets = new Float32Array(B * N * 4);
  for (let bi = 0; bi < B; bi++) {
    const gts = gtsList[bi];
    if (gts.length === 0) continue;
    for (const g of gts) {
      const gw = g.x2 - g.x1;
      const gh = g.y2 - g.y1;
        // 候选层：stride 需能覆盖目标，且不得显著大于目标尺寸。
      // 关键：小目标若被大 stride 层（如 stride=64）抢占，该层会输出「高分但框形错误」
      // 的候选（框≈先验框），NMS 时压制小 stride 层的正确框（扣公母 0 命中的根因）。
      // 因此限制 stride <= 目标较大边，让小目标只在小 stride 层学习。
      const maxSide = Math.max(gw, gh);
      const valid = [];
      for (let i = 0; i < N; i++) {
        const s = priors[i][2];
        if (s > maxSide) continue;                         // 该层 stride 大于目标尺寸，不适合此目标
        const cx = priors[i][0];
        const cy = priors[i][1];
        if (cx < g.x1 || cx > g.x2 || cy < g.y1 || cy > g.y2) continue;
        // 该先验中心到 GT 四边的距离必须能落在 [0, regMax]（除以 stride 后），否则 DFL 目标被截断
        const dl = (cx - g.x1) / s;
        const dt = (cy - g.y1) / s;
        const dr = (g.x2 - cx) / s;
        const db = (g.y2 - cy) / s;
        if (Math.max(dl, dt, dr, db) > regMax) continue;
        valid.push(i);
      }
      if (valid.length === 0) continue;
      const vBoxes = valid.map((i) => {
        const s = priors[i][2];
        return [priors[i][0] - s / 2, priors[i][1] - s / 2, priors[i][0] + s / 2, priors[i][1] + s / 2];
      });
      const ious = vBoxes.map((vb) => computeIoU(vb, [g.x1, g.y1, g.x2, g.y2]));
      const sorted = ious.slice().sort((a, b) => b - a);
      const k = Math.min(topk, sorted.length);
      const sum = sorted.slice(0, k).reduce((s, v) => s + v, 0);
      const dynamicK = Math.max(cfg.minK || 1, Math.floor(sum));
      const order = valid
        .map((pi, a) => ({ pi, cost: iouFactor * (-Math.log(ious[a] + 1e-7)) }))
        .sort((x, y) => x.cost - y.cost);
      let assigned = 0;
      for (let t = 0; t < order.length && assigned < dynamicK; t++) {
        const pi = order[t].pi;
        const iou = ious[valid.indexOf(pi)];
        // 尺度感知下仍有低 IoU 匹配时跳过，交给其他层/GT
        if (iou < 0.02) continue;
        labels[bi * N + pi] = g.label;
        // QFL soft label：静态分配下先验框 IoU 天然偏低（先验尺寸=stride），
        // 直接用会让正样本分数被压到背景水平。改用固定较高目标，让分类拉开。
        iouScores[bi * N + pi] = 0.8;
        bboxTargets[(bi * N + pi) * 4 + 0] = g.x1;
        bboxTargets[(bi * N + pi) * 4 + 1] = g.y1;
        bboxTargets[(bi * N + pi) * 4 + 2] = g.x2;
        bboxTargets[(bi * N + pi) * 4 + 3] = g.y2;
        assigned++;
      }
    }
  }
  return { labels, iouScores, bboxTargets, numPriors: N, numClasses: C, batchSize: B };
}

// 用预测框做动态分配（对齐 Python DynamicSoftLabelAssigner）
// 返回 batch 维度：labels/iouScores [B,N]，bboxTargets [B,N*4]
function assignTargetsDynamic(priors, gtsList, predBoxesArr, cfg) {
  const N = priors.length;
  const C = cfg.numClasses;
  const topk = cfg.topk;
  const iouFactor = cfg.iouFactor;
  const B = gtsList.length;
  const labels = new Int32Array(B * N).fill(C);
  const iouScores = new Float32Array(B * N);
  const bboxTargets = new Float32Array(B * N * 4);
  for (let bi = 0; bi < B; bi++) {
    const gts = gtsList[bi];
    const pBoxes = predBoxesArr[Math.min(bi, predBoxesArr.length - 1)];
    if (!pBoxes) continue;
    const valid = [];
    for (let i = 0; i < N; i++) {
      const cx = priors[i][0];
      const cy = priors[i][1];
      for (const g of gts) {
        if (cx >= g.x1 && cx <= g.x2 && cy >= g.y1 && cy <= g.y2) { valid.push(i); break; }
      }
    }
    if (gts.length === 0 || valid.length === 0) continue;
    const ious = valid.map((i) => gts.map((g) => computeIoU(pBoxes[i], [g.x1, g.y1, g.x2, g.y2])));
    const dynamicKs = [];
    for (let g = 0; g < gts.length; g++) {
      const col = ious.map((r) => r[g]).sort((a, b) => b - a);
      const k = Math.min(topk, col.length);
      const sum = col.slice(0, k).reduce((s, v) => s + v, 0);
      dynamicKs.push(Math.max(cfg.minK || 1, Math.floor(sum)));
    }
    const matched = new Map();
    for (let g = 0; g < gts.length; g++) {
      const order = valid
        .map((pi, a) => ({ pi, cost: iouFactor * (-Math.log(ious[a][g] + 1e-7)) }))
        .sort((x, y) => x.cost - y.cost);
      for (let t = 0; t < Math.min(dynamicKs[g], order.length); t++) {
        const pi = order[t].pi;
        const iou = ious[valid.indexOf(pi)][g];
        if (iou < (cfg.assignIouThr == null ? 0.3 : cfg.assignIouThr)) continue;
        const prev = matched.get(pi);
        if (!prev || iou > prev.iou) matched.set(pi, { gt: g, iou });
      }
    }
    for (const [pi, m] of matched) {
      const g = gts[m.gt];
      labels[bi * N + pi] = g.label;
      iouScores[bi * N + pi] = m.iou;
      bboxTargets[(bi * N + pi) * 4 + 0] = g.x1;
      bboxTargets[(bi * N + pi) * 4 + 1] = g.y1;
      bboxTargets[(bi * N + pi) * 4 + 2] = g.x2;
      bboxTargets[(bi * N + pi) * 4 + 3] = g.y2;
    }
  }
  return { labels, iouScores, bboxTargets, numPriors: N, numClasses: C, batchSize: B };
}

// 张量版解码：preds [B, N, C+4*(regMax+1)] -> 角点张量 [B, N, 4]
function decodeBoxesTF(preds, priors, cfg) {
  const B = preds.shape[0];
  const N = preds.shape[1];
  const C = cfg.numClasses;
  const regMax = cfg.regMax;
  const regCh = 4 * (regMax + 1);
  const regPred = preds.slice([0, 0, C], [B, N, regCh]);
  const priorsT = tf.tensor2d(priors, [N, 4], 'float32').reshape([1, N, 4]);
  const regSoftmax = tf.softmax(regPred.reshape([B, N, 4, regMax + 1]), 3);
  const project = tf.linspace(0, regMax, regMax + 1).reshape([1, 1, 1, regMax + 1]);
  const disPred = regSoftmax.mul(project).sum(3).mul(priorsT.slice([0, 0, 2], [1, N, 1])); // [B,N,4]
  const pts = priorsT.slice([0, 0, 0], [1, N, 2]);
  const x1 = pts.sub(disPred.slice([0, 0, 0], [B, N, 1]));
  const y1 = pts.sub(disPred.slice([0, 0, 1], [B, N, 1]));
  const x2 = pts.add(disPred.slice([0, 0, 2], [B, N, 1]));
  const y2 = pts.add(disPred.slice([0, 0, 3], [B, N, 1]));
  return { boxes: tf.concat([x1, y1, x2, y2], 2) };
}

// ---------- 损失（浏览器侧，非 tidy） ----------
function sigmoidCrossEntropy(target, logits) {
  const p = tf.sigmoid(logits);
  const eps = 1e-7;
  const t1 = target.mul(tf.log(p.add(eps)));
  const t2 = tf.sub(1, target).mul(tf.log(tf.sub(1, p).add(eps)));
  return t1.add(t2).neg();
}

function distance2bboxNoTidy(points, distance, maxShape) {
  const n = points.shape[0];
  const x1 = points.slice([0, 0], [n, 1]).sub(distance.slice([0, 0], [n, 1]));
  const y1 = points.slice([0, 1], [n, 1]).sub(distance.slice([0, 1], [n, 1]));
  const x2 = points.slice([0, 0], [n, 1]).add(distance.slice([0, 2], [n, 1]));
  const y2 = points.slice([0, 1], [n, 1]).add(distance.slice([0, 3], [n, 1]));
  if (!maxShape) return tf.concat([x1, y1, x2, y2], 1);
  return tf.concat([
    tf.clipByValue(x1, 0, maxShape[1]),
    tf.clipByValue(y1, 0, maxShape[0]),
    tf.clipByValue(x2, 0, maxShape[1]),
    tf.clipByValue(y2, 0, maxShape[0]),
  ], 1);
}

function bbox2distanceNoTidy(points, bbox) {
  const n = points.shape[0];
  const left = points.slice([0, 0], [n, 1]).sub(bbox.slice([0, 0], [n, 1]));
  const top = points.slice([0, 1], [n, 1]).sub(bbox.slice([0, 1], [n, 1]));
  const right = bbox.slice([0, 2], [n, 1]).sub(points.slice([0, 0], [n, 1]));
  const bottom = bbox.slice([0, 3], [n, 1]).sub(points.slice([0, 1], [n, 1]));
  return tf.concat([left, top, right, bottom], 1);
}

// pred/target: [B, N, 4] -> 返回 [B, N] 的 GIoU loss
function giouLossNoTidy(pred, target) {
  const B = pred.shape[0];
  const N = pred.shape[1];
  const M = B * N;
  const lt = tf.maximum(pred.slice([0, 0, 0], [B, N, 2]), target.slice([0, 0, 0], [B, N, 2]));
  const rb = tf.minimum(pred.slice([0, 0, 2], [B, N, 2]), target.slice([0, 0, 2], [B, N, 2]));
  const wh = rb.sub(lt).clipByValue(0, Infinity);
  const overlap = wh.slice([0, 0, 0], [B, N, 1]).reshape([M]).mul(wh.slice([0, 0, 1], [B, N, 1]).reshape([M]));
  const ap = pred.slice([0, 0, 2], [B, N, 1]).sub(pred.slice([0, 0, 0], [B, N, 1])).reshape([M])
    .mul(pred.slice([0, 0, 3], [B, N, 1]).sub(pred.slice([0, 0, 1], [B, N, 1])).reshape([M]));
  const ag = target.slice([0, 0, 2], [B, N, 1]).sub(target.slice([0, 0, 0], [B, N, 1])).reshape([M])
    .mul(target.slice([0, 0, 3], [B, N, 1]).sub(target.slice([0, 0, 1], [B, N, 1])).reshape([M]));
  const union = ap.add(ag).sub(overlap).maximum(1e-6);
  const ious = overlap.div(union);
  const eLt = tf.minimum(pred.slice([0, 0, 0], [B, N, 2]), target.slice([0, 0, 0], [B, N, 2]));
  const eRb = tf.maximum(pred.slice([0, 0, 2], [B, N, 2]), target.slice([0, 0, 2], [B, N, 2]));
  const eWh = eRb.sub(eLt).clipByValue(0, Infinity);
  const eArea = eWh.slice([0, 0, 0], [B, N, 1]).reshape([M]).mul(eWh.slice([0, 0, 1], [B, N, 1]).reshape([M])).maximum(1e-6);
  const gious = ious.sub(eArea.sub(union).div(eArea));
  return tf.ones([M]).sub(gious).reshape([B, N]);
}

// 单个 batch 的损失（返回可微标量）
// preds: [B, N, C+4*(regMax+1)]，targets: {labels:[B,N], iouScores:[B,N], bboxTargets:[B,N*4]}
// 对 batch 内每个样本分别计算 QFL/DFL/GIoU 再取平均，避免只训练 batch 第 0 个样本。
function batchLoss(preds, targets, priors, cfg) {
  const C = cfg.numClasses;
  const regMax = cfg.regMax;
  const regCh = 4 * (regMax + 1);
  const B = preds.shape[0];
  const N = preds.shape[1];
  const priorsT = tf.tensor2d(priors, [N, 4], 'float32');
  const project = tf.linspace(0, regMax, regMax + 1).reshape([1, 1, 1, regMax + 1]);
  const labelsT = tf.tensor2d(targets.labels, [B, N], 'int32');
  const iouT = tf.tensor2d(targets.iouScores, [B, N], 'float32');
  const bboxT = tf.tensor2d(targets.bboxTargets, [B, N * 4], 'float32').reshape([B, N, 4]);

  const clsPred = preds.slice([0, 0, 0], [B, N, C]); // [B,N,C]
  const regPred = preds.slice([0, 0, C], [B, N, regCh]); // [B,N,regCh]

  const posMask = tf.cast(tf.less(labelsT, C), 'float32'); // [B,N]
  const numPos = posMask.sum().maximum(1);

  const regSoftmax = tf.softmax(regPred.reshape([B, N, 4, regMax + 1]), 3);
  const disPred = regSoftmax.mul(project).sum(3); // [B,N,4]
  const disPredScaled = disPred.mul(priorsT.slice([0, 2], [N, 1]).reshape([1, N, 1]));
  const pts = priorsT.slice([0, 0], [N, 2]).reshape([1, N, 2]);
  const decoded = tf.concat([
    pts.sub(disPredScaled.slice([0, 0, 0], [B, N, 2])),
    pts.add(disPredScaled.slice([0, 0, 2], [B, N, 2])),
  ], 2); // [B,N,4]

  // QFL 软标签：静态分配下先验框 IoU 天然偏低（先验尺寸=stride），直接用会压低正样本分数，
  // 故用固定较高目标（0.8）让分类拉开（bal40 已验证回归与分类均能收敛）。
  // 注：曾用「预测框 IoU」软标签对齐官方，但 TF.js 无 detach（customGrad 在 variableGrads 下不生效），
  // 会注入错误梯度导致回归退化；故回退为固定软标签，改用「收紧小目标层分配」解决扣公母问题。
  const predSigmoid = tf.sigmoid(clsPred);
  const onehot = tf.oneHot(labelsT, C).cast('float32'); // [B,N,C]
  const eps = 1e-7;
  const logP = tf.log(predSigmoid.add(eps));
  const log1mp = tf.log(tf.sub(1, predSigmoid).add(eps));
  // 负样本：所有通道 BCE(目标0) = -log(1-p)，调制因子 p^beta
  // 通道级监督（对齐官方 QFL）：负样本位置所有通道 + 正样本位置的非标签通道都压 0。
  // 旧实现按位置排除（1-posMask），正样本位置的 3 个非标签通道完全无监督，
  // 分数自由漂移到 0.99（stride=32 整行高分误检的根因）。
  // 注：负样本位置 labelsT=C，tf.oneHot 输出全 0，negChanMask=全 1，不受影响。
  const negChan = log1mp.neg(); // [B,N,C]
  const negChanMask = tf.sub(1, onehot); // [B,N,C]
  const qflNeg = negChan.mul(predSigmoid.pow(cfg.qflBeta)).mul(negChanMask).sum(2); // [B,N]
  // 正样本：标签通道 BCE(目标 = iouScores)
  const predAtLabel = predSigmoid.mul(onehot).sum(2); // [B,N]
  const scaleFactor = iouT.sub(predAtLabel).abs().pow(cfg.qflBeta); // [B,N]
  const posChan = logP.mul(iouT.reshape([B, N, 1])).add(log1mp.mul(tf.sub(1, iouT).reshape([B, N, 1]))).neg()
    .mul(onehot).sum(2); // [B,N]
  const qflPos = posChan.mul(scaleFactor).mul(posMask); // [B,N]
  // 归一化：正样本按 numPos、负样本按「全部位置x通道数 - 正样本数」（通道级）分别归一。
  const numNegChan = negChanMask.sum().maximum(1);
  const lossQfl = qflNeg.sum().div(numNegChan).add(qflPos.sum().div(numPos)).mul(cfg.lossQflWeight);

  const distTarget = tf.concat([
    pts.sub(bboxT.slice([0, 0, 0], [B, N, 2])),
    bboxT.slice([0, 0, 2], [B, N, 2]).sub(pts),
  ], 2).div(priorsT.slice([0, 2], [N, 1]).reshape([1, N, 1]))
    .clipByValue(0, regMax - 0.1); // [B,N,4]

  const left = distTarget.floor().cast('int32');
  const right = left.add(1).cast('int32');
  const weightLeft = tf.cast(right, 'float32').sub(distTarget);
  const weightRight = distTarget.sub(tf.cast(left, 'float32'));
  const onehotLeft = tf.oneHot(left.reshape([-1]), regMax + 1).cast('float32').reshape([B, N, 4, regMax + 1]);
  const onehotRight = tf.oneHot(right.reshape([-1]), regMax + 1).cast('float32').reshape([B, N, 4, regMax + 1]);
  const logSoftmax = tf.log(regSoftmax.add(1e-9));
  const ceLeft = logSoftmax.mul(onehotLeft).sum(3).neg();
  const ceRight = logSoftmax.mul(onehotRight).sum(3).neg();
  const dfl = ceLeft.mul(weightLeft).add(ceRight.mul(weightRight)).sum(2)
    .mul(posMask).sum().div(numPos.mul(4).maximum(1)).mul(cfg.lossDflWeight);

  const clsSigmoid = tf.sigmoid(clsPred);
  const weightPerPrior = clsSigmoid.max(2).reshape([B, N, 1]).mul(posMask.reshape([B, N, 1]));
  const gAll = giouLossNoTidy(decoded, bboxT); // [B,N]
  const lossBbox = gAll.mul(weightPerPrior.reshape([B, N])).sum()
    .div(weightPerPrior.sum().maximum(1)).mul(cfg.lossBboxWeight);

  const total = lossQfl.add(lossBbox).add(dfl);
  total.__parts = { qfl: lossQfl, bbox: lossBbox, dfl };
  // 记录分项数值（供训练脚本读取，避免 dispose 后取值失败）
  try {
    window.__lastParts = {
      qfl: lossQfl.dataSync()[0], bbox: lossBbox.dataSync()[0], dfl: dfl.dataSync()[0],
    };
  } catch (e) { /* 忽略 */ }
  return total;
}

// 主训练入口（由 train-webgpu.js 调用）
window.runTraining = async function runTraining(cfg) {
  await tf.setBackend('webgpu');
  await tf.ready();
  const backend = tf.getBackend();
  if (backend !== 'webgpu') throw new Error(`WebGPU 后端未激活，当前: ${backend}`);
  console.log(`[browser] TFJS ${tf.version_core} backend=${backend}`);

  P.cfg = cfg;
  P.priors = buildCenterPriors(cfg);
  const manifest = await (await fetch('/api/samples')).json();
  P.train = manifest.train;
  P.val = manifest.val;
  console.log(`[browser] 训练集 ${P.train.length} 张, 验证集 ${P.val.length} 张, priors ${P.priors.length}`);

  // 加载与 Node 侧同源的模型构建模块（浏览器版 UMD，挂载到 window.__nanodet）
  const { buildNanoDetPlus } = window.__nanodet;
  // variant: cls 与 reg 使用独立卷积塔（对齐 Python NanoDetPlusHead 的任务分离设计），
  // 避免回归梯度通过共享塔压制分类分数。
  const { model } = buildNanoDetPlus(cfg, { forTraining: false, variant: 'split' });

  P._dbg = true;
  // 诊断模式：cfg.clsOnlySteps>0 时，前 N 步只用分类损失（QFL），用于确认分类梯度是否有效
  const clsOnlySteps = cfg.clsOnlySteps || 0;
  const optimizer = tf.train.adam(cfg.learningRate);
  const size = cfg.inputSize;
  const totalSteps = cfg.epochs * Math.max(1, Math.ceil(P.train.length / cfg.batchSize));
  let step = 0;

  function lrAt(s) {
    if (s < cfg.warmupSteps) {
      return cfg.learningRate * (cfg.warmupRatio + (1 - cfg.warmupRatio) * (s / Math.max(1, cfg.warmupSteps)));
    }
    const t = (s - cfg.warmupSteps) / Math.max(1, totalSteps - cfg.warmupSteps);
    const minRatio = 0.00005 / cfg.learningRate;
    return cfg.learningRate * (minRatio + (1 - minRatio) * (1 + Math.cos(Math.PI * t)) / 2);
  }

  let bestVal = Infinity;
  let bestEpoch = 0;
  let bestWeights = null;
  let lastWeights = null;
  let lastEpoch = 0;

  for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
    const order = P.train.map((_, i) => i);
    const rng = mulberry32(cfg.seed + epoch);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }

    let lossSum = 0;
    let batches = 0;
    const t0 = performance.now();

    for (let bi = 0; bi < order.length; bi += cfg.batchSize) {
      const idxs = order.slice(bi, bi + cfg.batchSize);
      const n = idxs.length;
      const xs = new Float32Array(n * size * size * 3);
      const gtList = [];
      for (let k = 0; k < n; k++) {
        const item = P.train[idxs[k]];
        const raw = await loadRaw(item);
        // 诊断开关：cfg.noAugment 时跳过增强，用于对照增强对分类收敛的影响
        const aug = cfg.noAugment ? { data: raw, flipH: false, flipV: false } : augmentRaw(raw, size, cfg.augment, rng);
        xs.set(aug.data, k * size * size * 3);
        const boxes = (item.boxes || []).map((b) => {
          let x1 = (b.cx - b.w / 2) * size;
          let y1 = (b.cy - b.h / 2) * size;
          let x2 = (b.cx + b.w / 2) * size;
          let y2 = (b.cy + b.h / 2) * size;
          if (aug.flipH) { const t = x1; x1 = size - x2; x2 = size - t; }
          if (aug.flipV) { const t = y1; y1 = size - y2; y2 = size - t; }
          return { label: b.label, x1, y1, x2, y2 };
        });
        gtList.push(boxes);
      }
      const xt = tf.tensor4d(xs, [n, size, size, 3]);

      // 目标分配：训练用静态分配（先验框），保证冷启动阶段有稳定正样本；
      // 动态分配在预测框未收敛时正样本极少（曾导致 numPos=0、损失近万）。
      const targets = assignTargets(P.priors, gtList, cfg.head);

      optimizer.learningRate = lrAt(step);
      const loss = tf.variableGrads(() => {
        // training:true 让 BN 用 batch 统计量并更新滑动平均（否则导出模型推理退化）
        const preds = model.apply(xt, { training: true });
        const arr = Array.isArray(preds) ? preds[0] : preds;
        const N = P.priors.length;
        const regCh = 4 * (cfg.head.regMax + 1);
        const outCh = cfg.numClasses + regCh;
        const p = arr.rank === 3 ? arr.slice([0, 0, 0], [n, N, outCh]).reshape([n, N, outCh]) : arr;
        if (step < clsOnlySteps) {
          // 仅分类损失（sep 归一化），验证分类梯度能否拉高 GT 分数
          const clsPred = p.slice([0, 0, 0], [n, N, cfg.numClasses]);
          const ps = tf.sigmoid(clsPred);
          const onehot = tf.oneHot(tf.tensor2d(targets.labels, [n, N], 'int32'), cfg.numClasses).cast('float32');
          const posMask = tf.cast(tf.less(tf.tensor2d(targets.labels, [n, N], 'int32'), cfg.numClasses), 'float32');
          const numPos = posMask.sum().maximum(1);
          const numNeg = tf.sub(1, posMask).sum().mul(cfg.numClasses).maximum(1);
          const eps = 1e-7;
          const logP = tf.log(ps.add(eps)), log1mp = tf.log(tf.sub(1, ps).add(eps));
          const pos = logP.mul(onehot).sum(2).neg().mul(posMask).sum().div(numPos);
          const neg = log1mp.neg().mul(tf.sub(1, posMask).reshape([n, N, 1])).sum().div(numNeg);
          return pos.add(neg);
        }
        return batchLoss(p, targets, P.priors, cfg.head);
      });
      if (P._dbg && step === 0) {
        // 打印首个 batch 的原始 logit 统计：GT 位置 vs 背景
        const Np0 = P.priors.length;
        const x0 = tf.tensor4d(xs, [n, size, size, 3]);
        const p0 = model.predict(x0);
        const arr0 = await (Array.isArray(p0) ? p0[0] : p0).array();
        let posLogit = 0, posCnt = 0, bgLogit = 0, bgCnt = 0;
        for (let b = 0; b < n; b++) {
          for (let i = 0; i < Np0; i++) {
            const lb = targets.labels[b * Np0 + i];
            if (lb < cfg.numClasses) { posLogit += arr0[b][i][lb]; posCnt++; }
            else { for (let c = 0; c < cfg.numClasses; c++) { bgLogit += arr0[b][i][c]; bgCnt++; } }
          }
        }
        console.log(`[dbg] step0 原始logit: GT=${(posLogit / posCnt).toFixed(3)}(n=${posCnt}) 背景=${(bgLogit / bgCnt).toFixed(3)}`);
        x0.dispose(); p0.dispose();
      }
      if (P._dbg && step % 20 === 0) {
        const v = loss.value.dataSync()[0];
        let numPos = 0;
        for (let i = 0; i < targets.labels.length; i++) if (targets.labels[i] < cfg.numClasses) numPos++;
        // 分项占比：确认分类损失是否被回归项压制
        const pt = window.__lastParts || { qfl: 0, bbox: 0, dfl: 0 };
        console.log(`[dbg] step=${step} loss=${Number.isFinite(v) ? v.toFixed(3) : 'NaN/Inf'} qfl=${pt.qfl.toFixed(4)} bbox=${pt.bbox.toFixed(4)} dfl=${pt.dfl.toFixed(4)} numPos=${numPos}`);
      }
      const clipped = {};
      for (const k in loss.grads) {
        const g = loss.grads[k];
        clipped[k] = tf.clipByValue(g, -cfg.gradClip, cfg.gradClip);
        g.dispose();
      }
      optimizer.applyGradients(clipped);
      Object.values(clipped).forEach((g) => g.dispose());
      lossSum += loss.value.dataSync()[0];
      loss.value.dispose();
      xt.dispose();
      step++;
      batches++;
      // 诊断：第一个 epoch 里每个 batch 后测 train[0] 的 GT 分数（与 diag-real 对比）
      if (P._dbg && epoch === 1 && step % 5 === 0) {
        try {
          const item = P.train[0];
          const raw0 = await loadRaw(item);
          const x0 = tf.tensor4d(raw0, [1, size, size, 3]);
          const p0 = model.predict(x0);
          const a0 = await (Array.isArray(p0) ? p0[0] : p0).array();
          const gts0 = (item.boxes || []).map((b) => ({
            label: b.label,
            x1: (b.cx - b.w / 2) * size, y1: (b.cy - b.h / 2) * size,
            x2: (b.cx + b.w / 2) * size, y2: (b.cy + b.h / 2) * size,
          }));
          let ps = 0, pn = 0, bs = 0, bn = 0;
          for (let i = 0; i < P.priors.length; i++) {
            const cx = P.priors[i][0], cy = P.priors[i][1];
            let inGt = false;
            for (const g of gts0) {
              if (cx >= g.x1 && cx <= g.x2 && cy >= g.y1 && cy <= g.y2) { ps += 1 / (1 + Math.exp(-a0[0][i][g.label])); pn++; inGt = true; break; }
            }
            if (!inGt) for (let c = 0; c < cfg.numClasses; c++) { bs += 1 / (1 + Math.exp(-a0[0][i][c])); bn++; }
          }
          console.log(`[dbg] epoch1 step=${step} train0: GT=${(ps / pn).toFixed(4)} 背景=${(bs / bn).toFixed(4)}`);
          x0.dispose();
        } catch (e) { console.log('[dbg] 中途诊断失败:', e.message); }
      }
    }

    const valLoss = await evaluate(model, cfg);
    const trainLoss = lossSum / Math.max(1, batches);
    console.log(`[browser] Epoch ${epoch}/${cfg.epochs} trainLoss=${trainLoss.toFixed(4)} valLoss=${valLoss.toFixed(4)} lr=${optimizer.learningRate.toFixed(6)} time=${((performance.now() - t0) / 1000).toFixed(1)}s`);
    // 诊断：统计训练图 GT 候选位置的分类分数 vs 背景，确认分类是否在学
    if (epoch % 5 === 0 || epoch === 1) {
      try {
        const item = P.train[0];
        const raw = await loadRaw(item);
        const xt = tf.tensor4d(raw, [1, size, size, 3]);
        const preds = model.predict(xt);
        const arr = Array.isArray(preds) ? preds[0] : preds;
        const regCh = 4 * (cfg.head.regMax + 1);
        const outCh = cfg.numClasses + regCh;
        const Np0 = P.priors.length;
        const p = arr.rank === 3 ? arr.slice([0, 0, 0], [1, Np0, outCh]).reshape([1, Np0, outCh]) : arr;
        const a = await p.array();
        const gts = (item.boxes || []).map((b) => ({
          label: b.label,
          x1: (b.cx - b.w / 2) * size, y1: (b.cy - b.h / 2) * size,
          x2: (b.cx + b.w / 2) * size, y2: (b.cy + b.h / 2) * size,
        }));
        let posSum = 0, posN = 0, bgSum = 0, bgN = 0;
        const Np = P.priors.length;
        // 用 assignTargets 得到真实正样本位置，只统计这些位置的分数（才是分类学到的证据）
        const t0 = assignTargets(P.priors, [gts], cfg.head);
        for (let i = 0; i < Np; i++) {
          if (t0.labels[i] < cfg.numClasses) {
            posSum += 1 / (1 + Math.exp(-a[0][i][t0.labels[i]])); posN++;
          } else {
            for (let c = 0; c < cfg.numClasses; c++) { bgSum += 1 / (1 + Math.exp(-a[0][i][c])); bgN++; }
          }
        }
        console.log(`[diag] epoch${epoch} 正样本位置平均分数=${(posSum / posN).toFixed(4)}(n=${posN}) 背景平均=${(bgSum / bgN).toFixed(4)}`);
        // 额外：统计正样本位置中分数 >0.5 的比例
        let highN = 0;
        for (let i = 0; i < Np; i++) {
          if (t0.labels[i] < cfg.numClasses && 1 / (1 + Math.exp(-a[0][i][t0.labels[i]])) > 0.5) highN++;
        }
        console.log(`[diag] epoch${epoch} 正样本位置分数>0.5 比例=${(highN / posN).toFixed(3)} (${highN}/${posN})`);
        p.dispose(); xt.dispose();
      } catch (e) { console.log('[diag] 分数诊断失败:', e.message); }
    }

    if (valLoss < bestVal) {
      bestVal = valLoss;
      bestEpoch = epoch;
      if (bestWeights) bestWeights.forEach((w) => w.dispose());
      bestWeights = model.getWeights().map((w) => w.clone());
      console.log(`[browser] 最佳模型 epoch=${epoch} valLoss=${valLoss.toFixed(4)}`);
    }
    // 记录最后一个 epoch 的权重（回归通常随训练变好，valLoss 可能因分类项早期低而误选早期模型）
    if (lastWeights) lastWeights.forEach((w) => w.dispose());
    lastWeights = model.getWeights().map((w) => w.clone());
    lastEpoch = epoch;
  }

  // 导出最终 epoch 权重：valLoss 早期常因分类项权重变化而最低，但回归尚未学好；
  // 检测效果取决于回归，故导出 last epoch（回归更充分）。best 信息仅作记录。
  if (lastWeights) {
    model.setWeights(lastWeights);
    lastWeights.forEach((w) => w.dispose());
  } else if (bestWeights) {
    model.setWeights(bestWeights);
    bestWeights.forEach((w) => w.dispose());
  }

  // 诊断：训练结束后，用推理模式对训练图/测试图前向，确认输出是否随输入变化。
  const diagOf = async (m, item) => {
    const raw = await loadRaw(item);
    const xt = tf.tensor4d(raw, [1, size, size, 3]);
    const p = m.predict(xt);
    const arr = Array.isArray(p) ? p[0] : p;
    const a = await arr.array();
    let sum = 0;
    for (let i = 0; i < a[0].length; i++) for (let j = 0; j < 4; j++) sum += a[0][i][j];
    const head = Array.from(a[0][0].slice(0, 4));
    xt.dispose();
    return { sum, head };
  };
  try {
    const t0 = await diagOf(model, P.train[0]);
    const t1 = await diagOf(model, P.train[1]);
    console.log(`[diag] 内存模型 predict: 训练图0和=${t0.sum.toFixed(2)} 训练图1和=${t1.sum.toFixed(2)} 差=${Math.abs(t0.sum - t1.sum).toFixed(4)}`);
    console.log(`[diag] 内存模型 训练图0 head=[${t0.head.map((x) => x.toFixed(4))}]`);
  } catch (e) {
    console.log('[diag] 内存模型诊断失败:', e.message);
  }

  let latest = null;
  const saveHandler = tf.io.withSaveHandler(async (artifacts) => {
    latest = artifacts;
    return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
  });
  await model.save(saveHandler, { includeOptimizer: false });
  if (!latest) throw new Error('模型导出失败');
  // 诊断：从导出 artifacts 重新加载模型，测同一张图，对比内存模型输出
  try {
    const reloaded = await tf.loadLayersModel(tf.io.fromMemory({
      modelTopology: latest.modelTopology,
      weightSpecs: latest.weightSpecs,
      weightData: latest.weightData,
    }));
    const r0 = await diagOf(reloaded, P.train[0]);
    const r1 = await diagOf(reloaded, P.train[1]);
    console.log(`[diag] 重载模型 predict: 训练图0和=${r0.sum.toFixed(2)} 训练图1和=${r1.sum.toFixed(2)} 差=${Math.abs(r0.sum - r1.sum).toFixed(4)}`);
    console.log(`[diag] 重载模型 训练图0 head=[${r0.head.map((x) => x.toFixed(4))}]`);
  } catch (e) { console.log('[diag] 重载模型诊断失败:', e.message); }

  function bytesToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let str = '';
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      str += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(str);
  }

  return {
    backend,
    bestEpoch,
    bestValLoss: bestVal,
    lastEpoch,
    format: latest.format,
    generatedBy: latest.generatedBy,
    modelTopology: latest.modelTopology,
    weightSpecs: latest.weightSpecs,
    weightsBase64: bytesToBase64(latest.weightData),
    classNames: cfg.classNames,
    inputSize: cfg.inputSize,
  };
};

async function evaluate(model, cfg) {
  const size = cfg.inputSize;
  const n = P.val.length;
  if (n === 0) return 0;
  const N = P.priors.length;
  let sum = 0;
  const rng = mulberry32(cfg.seed);
  // 逐样本评估（原实现只取 batch 第 0 个样本，导致 5 张验证图只评估 1 张）
  for (let k = 0; k < n; k++) {
    const item = P.val[k];
    const raw = await loadRaw(item);
    const aug = augmentRaw(raw, size, null, rng);
    const xt = tf.tensor4d(aug.data, [1, size, size, 3]);
    const gtList = [(item.boxes || []).map((b) => ({
      label: b.label,
      x1: (b.cx - b.w / 2) * size,
      y1: (b.cy - b.h / 2) * size,
      x2: (b.cx + b.w / 2) * size,
      y2: (b.cy + b.h / 2) * size,
    }))];
    const targets = assignTargets(P.priors, gtList, cfg.head);
    // 验证用推理模式（training:false），与导出后推理一致
    const preds = model.predict(xt);
    const arr = Array.isArray(preds) ? preds[0] : preds;
    const regCh = 4 * (cfg.head.regMax + 1);
    const outCh = cfg.numClasses + regCh;
    const p = arr.rank === 3 ? arr.slice([0, 0, 0], [1, N, outCh]).reshape([1, N, outCh]) : arr;
    const loss = batchLoss(p, targets, P.priors, cfg.head);
    sum += loss.dataSync()[0];
    loss.dispose();
    p.dispose();
    xt.dispose();
  }
  return sum / n;
}
