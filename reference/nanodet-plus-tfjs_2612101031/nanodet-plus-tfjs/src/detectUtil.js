// NanoDet-Plus 检测工具：中心先验、距离编解码、IoU/GIoU、NMS、图层工具
// 对齐 nanodet-plus 的 util/box_transform.py、loss/iou_loss.py、module/nms.py
const tf = require('@tensorflow/tfjs');

// ---------- 中心先验 ----------
// 生成 [N,4] (cx, cy, stride, stride)，N 为所有 FPN 层网格点数之和
// 对齐 Python NanoDet-Plus gen_priors：中心在 (x+0.5)*stride
function buildCenterPriors(cfg) {
  const size = cfg.inputSize;
  const priors = [];
  for (const stride of cfg.head.strides) {
    const h = Math.ceil(size / stride);
    const w = Math.ceil(size / stride);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        priors.push([(x + 0.5) * stride, (y + 0.5) * stride, stride, stride]);
      }
    }
  }
  return priors;
}

// ---------- 距离 <-> 框 ----------
// points [N,2], distance [N,4] -> xyxy [N,4]，并裁剪到 [0,maxShape]
function distance2bbox(points, distance, maxShape) {
  return tf.tidy(() => {
    const n = points.shape[0];
    const x1 = points.slice([0, 0], [n, 1]).sub(distance.slice([0, 0], [n, 1]));
    const y1 = points.slice([0, 1], [n, 1]).sub(distance.slice([0, 1], [n, 1]));
    const x2 = points.slice([0, 0], [n, 1]).add(distance.slice([0, 2], [n, 1]));
    const y2 = points.slice([0, 1], [n, 1]).add(distance.slice([0, 3], [n, 1]));
    const out = tf.concat([x1, y1, x2, y2], 1);
    if (!maxShape) return out;
    return tf.concat([
      out.slice([0, 0], [n, 1]).clipByValue(0, maxShape[1]),
      out.slice([0, 1], [n, 1]).clipByValue(0, maxShape[0]),
      out.slice([0, 2], [n, 1]).clipByValue(0, maxShape[1]),
      out.slice([0, 3], [n, 1]).clipByValue(0, maxShape[0]),
    ], 1);
  });
}

// bbox xyxy -> 到中心点的四向距离 [N,4]
function bbox2distance(points, bbox) {
  return tf.tidy(() => {
    const n = points.shape[0];
    const left = points.slice([0, 0], [n, 1]).sub(bbox.slice([0, 0], [n, 1]));
    const top = points.slice([0, 1], [n, 1]).sub(bbox.slice([0, 1], [n, 1]));
    const right = bbox.slice([0, 2], [n, 1]).sub(points.slice([0, 0], [n, 1]));
    const bottom = bbox.slice([0, 3], [n, 1]).sub(points.slice([0, 1], [n, 1]));
    return tf.concat([left, top, right, bottom], 1);
  });
}

// ---------- IoU / GIoU ----------
// boxes1 [N,4], boxes2 [M,4] xyxy -> [N,M]
function bboxOverlaps(boxes1, boxes2, mode = 'iou') {
  return tf.tidy(() => {
    const n1 = boxes1.shape[0];
    const n2 = boxes2.shape[0];
    const lt = tf.maximum(boxes1.slice([0, 0], [n1, 2]).reshape([n1, 1, 2]),
      boxes2.slice([0, 0], [n2, 2]).reshape([1, n2, 2]));
    const rb = tf.minimum(boxes1.slice([0, 2], [n1, 2]).reshape([n1, 1, 2]),
      boxes2.slice([0, 2], [n2, 2]).reshape([1, n2, 2]));
    const wh = rb.sub(lt).clipByValue(0, Infinity);
    const overlap = wh.slice([0, 0, 0], [n1, n2, 1]).reshape([n1, n2])
      .mul(wh.slice([0, 0, 1], [n1, n2, 1]).reshape([n1, n2]));
    const area1 = boxes1.slice([0, 2], [n1, 1]).sub(boxes1.slice([0, 0], [n1, 1]))
      .mul(boxes1.slice([0, 3], [n1, 1]).sub(boxes1.slice([0, 1], [n1, 1]))).reshape([n1, 1]);
    const area2 = boxes2.slice([0, 2], [n2, 1]).sub(boxes2.slice([0, 0], [n2, 1]))
      .mul(boxes2.slice([0, 3], [n2, 1]).sub(boxes2.slice([0, 1], [n2, 1]))).reshape([1, n2]);
    const union = area1.add(area2).sub(overlap).maximum(1e-6);
    const ious = overlap.div(union);
    if (mode === 'iou' || mode === 'iof') return mode === 'iou' ? ious : overlap.div(area1);
    const enclosedLt = tf.minimum(boxes1.slice([0, 0], [n1, 2]).reshape([n1, 1, 2]),
      boxes2.slice([0, 0], [n2, 2]).reshape([1, n2, 2]));
    const enclosedRb = tf.maximum(boxes1.slice([0, 2], [n1, 2]).reshape([n1, 1, 2]),
      boxes2.slice([0, 2], [n2, 2]).reshape([1, n2, 2]));
    const encloseWh = enclosedRb.sub(enclosedLt).clipByValue(0, Infinity);
    const encloseArea = encloseWh.slice([0, 0, 0], [n1, n2, 1]).reshape([n1, n2])
      .mul(encloseWh.slice([0, 0, 1], [n1, n2, 1]).reshape([n1, n2])).maximum(1e-6);
    return ious.sub(encloseArea.sub(union).div(encloseArea));
  });
}

// 对齐 GIoU 的逐元素损失：1 - giou（等长对齐）
function giouLoss(pred, target) {
  return tf.tidy(() => {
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
  });
}

// ---------- NMS ----------
function nms(boxes, scores, iouThr) {
  const n = boxes.length;
  const order = Array.from(scores).map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).map((x) => x[1]);
  const keep = [];
  const suppressed = new Array(n).fill(false);
  for (let i = 0; i < n; i++) {
    const idx = order[i];
    if (suppressed[idx]) continue;
    keep.push(idx);
    const [x1, y1, x2, y2] = boxes[idx];
    const areaA = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    for (let j = i + 1; j < n; j++) {
      const jdx = order[j];
      if (suppressed[jdx]) continue;
      const [a1, b1, a2, b2] = boxes[jdx];
      const ix1 = Math.max(x1, a1);
      const iy1 = Math.max(y1, b1);
      const ix2 = Math.min(x2, a2);
      const iy2 = Math.min(y2, b2);
      const iw = Math.max(0, ix2 - ix1);
      const ih = Math.max(0, iy2 - iy1);
      const inter = iw * ih;
      const areaB = Math.max(0, a2 - a1) * Math.max(0, b2 - b1);
      const union = areaA + areaB - inter;
      if (union > 0 && inter / union > iouThr) suppressed[jdx] = true;
    }
  }
  return keep;
}

// 多类 NMS：返回 [{box:[x1,y1,x2,y2], score, label}]
// scoreThr 支持数字（全局）或 {类索引: 阈值} 对象（每类阈值，未指定的类用全局值缺省 0.35）
function multiclassNms(bboxes, scores, numClasses, scoreThr, iouThr, maxNum) {
  const globalThr = typeof scoreThr === 'number' ? scoreThr : 0.35;
  const thrOf = (c) => (typeof scoreThr === 'object' && scoreThr != null && scoreThr[c] != null ? scoreThr[c] : globalThr);
  const out = [];
  for (let c = 0; c < numClasses; c++) {
    const thr = thrOf(c);
    const idxs = [];
    const boxes = [];
    const sc = [];
    for (let i = 0; i < scores.length; i++) {
      const s = scores[i][c];
      if (s > thr) {
        idxs.push(i);
        boxes.push(bboxes[i]);
        sc.push(s);
      }
    }
    if (idxs.length === 0) continue;
    const keep = nms(boxes, sc, iouThr);
    for (const k of keep) {
      out.push({ box: boxes[k], score: sc[k], label: c });
    }
  }
  out.sort((a, b) => b.score - a.score);
  return maxNum > 0 ? out.slice(0, maxNum) : out;
}

// ---------- 可序列化图层 ----------
// GroupNorm（对齐 nanodet 的 norm_cfg GN, num_groups=32）
class GroupNorm extends tf.layers.Layer {
  constructor(args = {}) {
    super(args);
    this.eps = args.eps == null ? 1e-5 : args.eps;
    this.numGroups = args.numGroups == null ? 32 : args.numGroups;
  }
  build(inputShape) {
    const ch = inputShape[inputShape.length - 1];
    // 自适应组数：取 <= numGroups 且能整除 ch 的最大值，保证各通道数都可用
    let g = Math.min(this.numGroups, ch);
    while (g > 1 && ch % g !== 0) g--;
    this.g = g;
    this.gamma = this.addWeight('gamma', [ch], 'float32', tf.initializers.ones());
    this.beta = this.addWeight('beta', [ch], 'float32', tf.initializers.zeros());
    this.built = true;
  }
  call(inputs) {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      const [n, h, w, c] = x.shape;
      // 组数从实际通道数动态计算，确保整除（build 阶段可能未正确设置 this.g）
      let g = Math.min(this.numGroups, c);
      while (g > 1 && c % g !== 0) g--;
      const cg = c / g;
      const reshaped = x.reshape([n, h, w, g, cg]);
      const mean = reshaped.mean(3, true);
      const varc = reshaped.sub(mean).square().mean(3, true);
      const normed = reshaped.sub(mean).div(varc.add(this.eps).sqrt());
      const out = normed.reshape([n, h, w, c]);
      return out.mul(this.gamma.read()).add(this.beta.read());
    });
  }
  getConfig() {
    const base = super.getConfig();
    return { ...base, eps: this.eps, numGroups: this.numGroups };
  }
  static get className() { return 'GroupNorm'; }
}
tf.serialization.registerClass(GroupNorm);

// Scale：可学习标量（对齐 module/scale.py）
class Scale extends tf.layers.Layer {
  constructor(args = {}) {
    super(args);
    this.scaleValue = args.scale == null ? 1.0 : args.scale;
  }
  build(inputShape) {
    this.scaleParam = this.addWeight('scale', [], 'float32', tf.initializers.constant({ value: this.scaleValue }));
    this.built = true;
  }
  call(inputs) {
    const x = Array.isArray(inputs) ? inputs[0] : inputs;
    return x.mul(this.scaleParam.read());
  }
  getConfig() {
    const base = super.getConfig();
    return { ...base, scale: this.scaleValue };
  }
  static get className() { return 'Scale'; }
}
tf.serialization.registerClass(Scale);

module.exports = {
  buildCenterPriors,
  distance2bbox,
  bbox2distance,
  bboxOverlaps,
  giouLoss,
  nms,
  multiclassNms,
  GroupNorm,
  Scale,
};
