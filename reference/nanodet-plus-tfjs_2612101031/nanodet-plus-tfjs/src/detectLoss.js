// NanoDet-Plus 检测损失：DynamicSoftLabelAssigner（JS 分配）+ QFL/DFL/GIoU（TF 可微）
// 对齐 nanodet/model/head/assigner/dsl_assigner.py、loss/gfocal_loss.py、loss/iou_loss.py
const tf = require('@tensorflow/tfjs');
const { distance2bbox, bbox2distance, giouLoss } = require('./detectUtil');

// 非 tidy 版本（供 detectionLoss 内部使用，避免嵌套 tidy 提前释放张量）
function distance2bboxNoTidy(points, distance, maxShape) {
  const n = points.shape[0];
  const x1 = points.slice([0, 0], [n, 1]).sub(distance.slice([0, 0], [n, 1]));
  const y1 = points.slice([0, 1], [n, 1]).sub(distance.slice([0, 1], [n, 1]));
  const x2 = points.slice([0, 0], [n, 1]).add(distance.slice([0, 2], [n, 1]));
  const y2 = points.slice([0, 1], [n, 1]).add(distance.slice([0, 3], [n, 1]));
  if (!maxShape) return tf.concat([x1, y1, x2, y2], 1);
  const cx1 = tf.clipByValue(x1, 0, maxShape[1]);
  const cy1 = tf.clipByValue(y1, 0, maxShape[0]);
  const cx2 = tf.clipByValue(x2, 0, maxShape[1]);
  const cy2 = tf.clipByValue(y2, 0, maxShape[0]);
  return tf.concat([cx1, cy1, cx2, cy2], 1);
}

function bbox2distanceNoTidy(points, bbox) {
  const n = points.shape[0];
  const left = points.slice([0, 0], [n, 1]).sub(bbox.slice([0, 0], [n, 1]));
  const top = points.slice([0, 1], [n, 1]).sub(bbox.slice([0, 1], [n, 1]));
  const right = bbox.slice([0, 2], [n, 1]).sub(points.slice([0, 0], [n, 1]));
  const bottom = bbox.slice([0, 3], [n, 1]).sub(points.slice([0, 1], [n, 1]));
  return tf.concat([left, top, right, bottom], 1);
}

function giouLossNoTidy(pred, target) {
  const n = pred.shape[0];
  const lt = tf.maximum(pred.slice([0, 0], [n, 2]), target.slice([0, 0], [n, 2]));
  const rb = tf.minimum(pred.slice([0, 2], [n, 2]), target.slice([0, 2], [n, 2]));
  const wh = rb.sub(lt).clipByValue(0, Infinity);
  const overlap = wh.slice([0, 0], [n, 1]).reshape([n]).mul(wh.slice([0, 1], [n, 1]).reshape([n]));
  const ap = pred.slice([0, 2], [n, 1]).sub(pred.slice([0, 0], [n, 1])).reshape([n])
    .mul(pred.slice([0, 3], [n, 1]).sub(pred.slice([0, 1], [n, 1])).reshape([n]));
  const ag = target.slice([0, 2], [n, 1]).sub(target.slice([0, 0], [n, 1])).reshape([n])
    .mul(target.slice([0, 3], [n, 1]).sub(target.slice([0, 1], [n, 1])).reshape([n]));
  const union = ap.add(ag).sub(overlap).maximum(1e-6);
  const ious = overlap.div(union);
  const eLt = tf.minimum(pred.slice([0, 0], [n, 2]), target.slice([0, 0], [n, 2]));
  const eRb = tf.maximum(pred.slice([0, 2], [n, 2]), target.slice([0, 2], [n, 2]));
  const eWh = eRb.sub(eLt).clipByValue(0, Infinity);
  const eArea = eWh.slice([0, 0], [n, 1]).reshape([n]).mul(eWh.slice([0, 1], [n, 1]).reshape([n])).maximum(1e-6);
  const gious = ious.sub(eArea.sub(union).div(eArea));
  return tf.ones([n]).sub(gious);
}

// ---------- 中心先验 ----------
function buildCenterPriors(cfg) {
  const size = cfg.inputSize;
  const priors = [];
  for (const stride of cfg.head.strides) {
    const n = Math.ceil(size / stride);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        priors.push([x * stride, y * stride, stride, stride]);
      }
    }
  }
  return priors; // [N,4] (cx, cy, stride, stride)
}

// ---------- 目标分配（JS 侧，不参与梯度） ----------
// 用 prior 中心点是否落入 GT 框筛选候选，再按 IoU 代价 + 动态 k 匹配。
// 与 Python 版差异：Python 用预测框 IoU 计算代价，此处用「中心距离」近似，
// 在训练早期预测框接近中心框，后期由预测分类分数参与 QFL 监督。
function assignTargets(priors, gtsList, cfg) {
  const N = priors.length;
  const C = cfg.numClasses;
  const topk = cfg.topk;
  const iouFactor = cfg.iouFactor;
  const labels = new Int32Array(N).fill(C); // 背景 = C
  const iouScores = new Float32Array(N);
  const bboxTargets = new Float32Array(N * 4);

  for (const gts of gtsList) {
    // 1) 中心落入 GT 的候选 prior
    const valid = [];
    for (let i = 0; i < N; i++) {
      const cx = priors[i][0];
      const cy = priors[i][1];
      for (const g of gts) {
        if (cx >= g.x1 && cx <= g.x2 && cy >= g.y1 && cy <= g.y2) {
          valid.push(i);
          break;
        }
      }
    }
    if (gts.length === 0 || valid.length === 0) continue;

    // 2) 候选 prior 与 GT 的 IoU（用 stride 构造先验框近似）
    const vBoxes = valid.map((i) => {
      const s = priors[i][2];
      return [priors[i][0] - s, priors[i][1] - s, priors[i][0] + s, priors[i][1] + s];
    });
    const ious = vBoxes.map((vb) => gts.map((g) => computeIoU(vb, [g.x1, g.y1, g.x2, g.y2])));

    // 3) 动态 k：每个 GT 取 IoU top-k 之和
    const dynamicKs = [];
    for (let g = 0; g < gts.length; g++) {
      const col = ious.map((r) => r[g]).sort((a, b) => b - a);
      const k = Math.min(topk, col.length);
      const sum = col.slice(0, k).reduce((s, v) => s + v, 0);
      dynamicKs.push(Math.max(1, Math.floor(sum)));
    }

    // 4) 每个 GT 选代价最小的 dynamic_k 个 prior
    const matched = new Map(); // priorIdx -> {gt, iou}
    for (let g = 0; g < gts.length; g++) {
      const order = valid
        .map((pi, a) => ({ pi, cost: iouFactor * (-Math.log(ious[a][g] + 1e-7)) }))
        .sort((x, y) => x.cost - y.cost);
      for (let t = 0; t < Math.min(dynamicKs[g], order.length); t++) {
        const pi = order[t].pi;
        const iou = ious[valid.indexOf(pi)][g];
        const prev = matched.get(pi);
        if (!prev || iou > prev.iou) matched.set(pi, { gt: g, iou });
      }
    }
    for (const [pi, m] of matched) {
      const g = gts[m.gt];
      labels[pi] = g.label;
      iouScores[pi] = m.iou;
      bboxTargets[pi * 4 + 0] = g.x1;
      bboxTargets[pi * 4 + 1] = g.y1;
      bboxTargets[pi * 4 + 2] = g.x2;
      bboxTargets[pi * 4 + 3] = g.y2;
    }
  }
  return { labels, iouScores, bboxTargets, numPriors: N, numClasses: C };
}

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

// 逐元素 sigmoid 交叉熵：-(t*log(p) + (1-t)*log(1-p))（非 tidy）
function sigmoidCrossEntropy(target, logits) {
  const p = tf.sigmoid(logits);
  const eps = 1e-7;
  const t1 = target.mul(tf.log(p.add(eps)));
  const t2 = tf.sub(1, target).mul(tf.log(tf.sub(1, p).add(eps)));
  return t1.add(t2).neg();
}

// ---------- 损失（TF 可微） ----------
// preds: [N, C+4*(regMax+1)]，targets: assignTargets 结果
// 注意：不使用 tf.tidy 包裹，避免与内部 tidy 冲突导致张量提前释放；
// 调用方负责 dispose 返回的 total 及 loss 分量。
function detectionLoss(preds, targets, priorsArr, cfg) {
  const C = cfg.numClasses;
  const regMax = cfg.regMax;
  const regCh = 4 * (regMax + 1);
  const flat = Array.isArray(preds) ? preds[0] : preds;
  const N = flat.shape[0];
  const clsPred = flat.slice([0, 0], [N, C]);
  const regPred = flat.slice([0, C], [N, regCh]);

  const labels = tf.tensor1d(targets.labels, 'int32');
  const iouScores = tf.tensor1d(targets.iouScores, 'float32');
  const posMask = tf.cast(tf.less(labels, C), 'float32').reshape([N, 1]);
  const numPos = posMask.sum().maximum(1);

  // --- QFL ---
  const predSigmoid = tf.sigmoid(clsPred);
  const bceNeg = sigmoidCrossEntropy(tf.zeros([N, C]), clsPred);
  const qflNeg = bceNeg.mul(predSigmoid.pow(cfg.qflBeta)).sum(1);
  const onehot = tf.oneHot(labels, C).cast('float32');
  const predAtLabel = predSigmoid.mul(onehot).sum(1);
  const scaleFactor = iouScores.sub(predAtLabel).abs().pow(cfg.qflBeta);
  const posClsPred = clsPred.mul(onehot);
  const bcePos = sigmoidCrossEntropy(iouScores.reshape([N, 1]), posClsPred).sum(1);
  const qflPos = bcePos.mul(scaleFactor).mul(posMask.reshape([N]));
  const lossQfl = qflNeg.add(qflPos).sum().div(numPos).mul(cfg.lossQflWeight);

  // --- 解码 ---
  const priors = tf.tensor2d(priorsArr, [N, 4], 'float32');
  const regSoftmax = tf.softmax(regPred.reshape([N, 4, regMax + 1]), 2);
  const project = tf.linspace(0, regMax, regMax + 1).reshape([1, 1, regMax + 1]);
  const disPred = regSoftmax.mul(project).sum(2); // [N,4]
  const disPredScaled = disPred.mul(priors.slice([0, 2], [N, 1]));
  const decoded = distance2bboxNoTidy(priors.slice([0, 0], [N, 2]), disPredScaled,
    [cfg.inputSize, cfg.inputSize]);

  const bboxT = tf.tensor2d(targets.bboxTargets, [N, 4], 'float32');
  const distTarget = bbox2distanceNoTidy(priors.slice([0, 0], [N, 2]), bboxT)
    .div(priors.slice([0, 2], [N, 1]))
    .clipByValue(0, regMax - 0.1);

  // --- DFL ---
  const left = distTarget.floor().cast('int32');
  const right = left.add(1).cast('int32');
  const weightLeft = tf.cast(right, 'float32').sub(distTarget);
  const weightRight = distTarget.sub(tf.cast(left, 'float32'));
  const onehotLeft = tf.oneHot(left.reshape([-1]), regMax + 1).cast('float32').reshape([N, 4, regMax + 1]);
  const onehotRight = tf.oneHot(right.reshape([-1]), regMax + 1).cast('float32').reshape([N, 4, regMax + 1]);
  const logSoftmax = tf.log(regSoftmax.add(1e-9));
  const ceLeft = logSoftmax.mul(onehotLeft).sum(2).neg();
  const ceRight = logSoftmax.mul(onehotRight).sum(2).neg();
  const dfl = ceLeft.mul(weightLeft).add(ceRight.mul(weightRight)).sum(1)
    .mul(posMask.reshape([N])).sum().div(numPos.mul(4).maximum(1)).mul(cfg.lossDflWeight);

  // --- GIoU ---
  const clsSigmoid = tf.sigmoid(clsPred);
  const weightPerPrior = clsSigmoid.max(1).reshape([N, 1]).mul(posMask);
  const gAll = giouLossNoTidy(decoded, bboxT);
  const lossBbox = gAll.mul(weightPerPrior.reshape([N])).sum()
    .div(weightPerPrior.sum().maximum(1)).mul(cfg.lossBboxWeight);

  return {
    total: lossQfl.add(lossBbox).add(dfl),
    lossQfl, lossBbox, dfl, numPos,
  };
}

module.exports = {
  buildCenterPriors,
  assignTargets,
  detectionLoss,
  computeIoU,
};
