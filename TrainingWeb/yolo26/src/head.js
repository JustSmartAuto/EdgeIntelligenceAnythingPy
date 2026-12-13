// head.js —— 检测头：DFL / make_anchors / dist2bbox / Detect
// 对齐 ultralytics/nn/modules/head.py 的 Detect（含 end2end 双分支与后处理）
(function (global) {
  'use strict';
  const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
  if (!TF) throw new Error('head.js 需要全局 tf');
  const NS = global.YOLO26;
  const { Module, Sequential, ModuleList } = NS.core;
  const { Conv, ConvBias, DWConv } = NS.layers;

  const PREDICT_MAX_DET = 300;

  // ---------- DFL（reg_max>1 时使用；固定积分核，非训练） ----------
  class DFL extends Module {
    constructor(c1) {
      super();
      this.c1 = c1;
      // weight [1,1,c1,1] = arange(c1)（HWIO）
      const w = TF.tensor1d(Array.from({ length: c1 }, (_, i) => i), 'float32')
        .reshape([1, 1, c1, 1]);
      this.addBuffer('weight', w);
    }
    // x: [B, 4*c1, A] -> [B, 4, A]
    forward(x) {
      const c1 = this.c1;
      const B = x.shape[0], A = x.shape[2];
      let y = x.reshape([B, 4, c1, A]);      // [B,4,c1,A]
      y = y.transpose([0, 2, 1, 3]);          // [B,c1,4,A]
      y = TF.softmax(y, 1);                   // softmax 沿 c1
      y = y.transpose([0, 2, 3, 1]);          // [B,4,A,c1] (NHWC)
      y = TF.conv2d(y, this.weight, [1, 1], 'valid'); // [B,4,A,1]
      return y.reshape([B, 4, A]);            // [B,4,A]
    }
  }

  function dflIdentity(x) { return x; }

  // ---------- make_anchors ----------
  // feats: 每层 [B,H,W,C]；strides: 每层 stride 数字
  // 返回 { anchors: [N,2], strides: [N] }
  function makeAnchors(feats, strides, offset) {
    offset = offset == null ? 0.5 : offset;
    const anchorList = [], strideList = [];
    for (let i = 0; i < feats.length; i++) {
      const h = feats[i].shape[1], w = feats[i].shape[2];
      const sx = TF.add(TF.range(0, w, 1, 'float32'), offset); // [w]
      const sy = TF.add(TF.range(0, h, 1, 'float32'), offset); // [h]
      const gx = sx.reshape([1, w]).tile([h, 1]);               // [h,w]
      const gy = sy.reshape([h, 1]).tile([1, w]);               // [h,w]
      anchorList.push(TF.stack([gx, gy], -1).reshape([h * w, 2])); // [hw,2]
      strideList.push(TF.fill([h * w], strides[i]));            // [hw]
    }
    return { anchors: TF.concat(anchorList, 0), strides: TF.concat(strideList, 0) };
  }

  // ---------- dist2bbox ----------
  // distance: [B,4,N]；anchors: [2,N]（已 transpose）；返回 [B,4,N]
  function dist2bbox(distance, anchors, xywh) {
    const lt = TF.slice(distance, [0, 0, 0], [-1, 2, -1]); // [B,2,N]
    const rb = TF.slice(distance, [0, 2, 0], [-1, 2, -1]); // [B,2,N]
    const x1y1 = TF.sub(anchors, lt);   // [B,2,N]
    const x2y2 = TF.add(anchors, rb);   // [B,2,N]
    if (xywh) {
      const cxy = TF.mul(TF.add(x1y1, x2y2), 0.5);
      const wh = TF.sub(x2y2, x1y1);
      return TF.concat([cxy, wh], 1);
    }
    return TF.concat([x1y1, x2y2], 1);
  }

  // ---------- Detect ----------
  class Detect extends Module {
    constructor(nc, reg_max, end2end, ch, legacy) {
      super();
      this.nc = nc;
      this.nl = ch.length;
      this.reg_max = reg_max;
      this.no = nc + reg_max * 4;
      this.stride = new Array(this.nl).fill(0); // 由模型构建时填充
      this.legacy = !!legacy;
      this._end2end = !!end2end;
      this.max_det = PREDICT_MAX_DET;
      this.training = false;
      this.trainSingle = false; // 训练时只跑 one2one 分支，省一半显存/时间
      this.xyxy = false;
      const c2 = Math.max(16, Math.floor(ch[0] / 4), reg_max * 4);
      const c3 = Math.max(ch[0], Math.min(nc, 100));
      this.c2 = c2; this.c3 = c3;

      const makeCv2 = (x) => new Sequential([
        new Conv(x, c2, 3, 1),
        new Conv(c2, c2, 3, 1),
        new ConvBias(c2, 4 * reg_max, 1, 1),
      ]);
      const makeCv3 = this.legacy
        ? (x) => new Sequential([
            new Conv(x, c3, 3, 1),
            new Conv(c3, c3, 3, 1),
            new ConvBias(c3, nc, 1, 1),
          ])
        : (x) => new Sequential([
            new Sequential([new DWConv(x, x, 3, 1), new Conv(x, c3, 1, 1)]),
            new Sequential([new DWConv(c3, c3, 3, 1), new Conv(c3, c3, 1, 1)]),
            new ConvBias(c3, nc, 1, 1),
          ]);

      this.sub('cv2', new ModuleList(ch.map(makeCv2)));
      this.sub('cv3', new ModuleList(ch.map(makeCv3)));
      if (reg_max > 1) this.sub('dfl', new DFL(reg_max)); else this.dfl = { forward: dflIdentity };

      if (this._end2end) {
        this.sub('one2one_cv2', new ModuleList(ch.map(makeCv2)));
        this.sub('one2one_cv3', new ModuleList(ch.map(makeCv3)));
      }
    }

    get hasOne2One() { return !!this.one2one_cv2; }
    get end2end() { return this.hasOne2One && (this._end2end || !this.cv2); }

    forwardHead(x, boxHead, clsHead) {
      const B = x[0].shape[0];
      const boxes = [], scores = [];
      for (let i = 0; i < this.nl; i++) {
        const bi = boxHead.list[i].forward(x[i]); // [B,H,W,4reg]
        const [, h, w, cb] = bi.shape;
        boxes.push(bi.reshape([B, cb, h * w]));    // [B,4reg,N_i]
        const si = clsHead.list[i].forward(x[i]); // [B,H,W,nc]
        scores.push(si.reshape([B, si.shape[3], h * w])); // [B,nc,N_i]
      }
      return { boxes: TF.concat(boxes, -1), scores: TF.concat(scores, -1), feats: x };
    }

    forward(x) {
      let preds = this.forwardHead(x, this.cv2, this.cv3);
      if (this.hasOne2One) {
        const one2one = this.forwardHead(x, this.one2one_cv2, this.one2one_cv3);
        if (this.training && this.trainSingle) {
          return { one2one: one2one };
        }
        preds = { one2many: preds, one2one: one2one };
      }
      if (this.training) return preds;
      const src = (preds.one2one !== undefined)
        ? (this.end2end ? preds.one2one : preds.one2many)
        : preds;
      let y = this.inference(src);
      if (this.end2end) y = this.postprocess(y.transpose([0, 2, 1]));
      return y;
    }

    // 训练/评估用：one2one 原始输出 → 像素尺度框 [B,4,N] 与类别 logits [B,nc,N]
    decodeHead(headOut, feats) {
      const boxes = this.getDecodeBoxes({ boxes: headOut.boxes, feats: feats });
      return { boxes: boxes, logits: headOut.scores };
    }

    // feats 形状变化时重建 anchors/strides（每次重建，避免缓存的张量被外层 tf.tidy 释放）
    getDecodeBoxes(x) {
      const made = makeAnchors(x.feats, this.stride, 0.5);
      const anchors = made.anchors.reshape([2, -1]); // [2,N]
      const strides = made.strides.reshape([1, -1]); // [1,N]
      const dbox = this.dfl.forward(x.boxes); // [B,4,N]
      const decoded = dist2bbox(dbox, anchors, !this.end2end && !this.xyxy); // [B,4,N]
      return TF.mul(decoded, strides);
    }

    inference(x) {
      const dbox = this.getDecodeBoxes(x);
      return TF.concat([dbox, TF.sigmoid(x.scores)], 1); // [B, 4+nc, N]
    }

    // 后处理（end2end）：输入 [B,N,4+nc]，输出 [B,k,6]
    postprocess(preds) {
      const nc = this.nc;
      const total = preds.shape[1];
      const boxes = TF.slice(preds, [0, 0, 0], [-1, -1, 4]);        // [B,N,4]
      const scores = TF.slice(preds, [0, 0, 4], [-1, -1, nc]);      // [B,N,nc]
      const k = Math.min(this.max_det, total);
      // 1) 按 anchor 最大类别分取 top-k anchor
      const maxScores = TF.max(scores, -1); // [B,N]
      const top1 = TF.topk(maxScores, k);
      const oriIndex = top1.indices; // [B,k]
      const selScores = TF.gather(scores, oriIndex, 1, 1, 0); // [B,k,nc]
      const flat = selScores.reshape([selScores.shape[0], k * nc]);
      const top2 = TF.topk(flat, k);
      const flatIdx = top2.indices; // [B,k]
      const conf = TF.expandDims(top2.values, -1); // [B,k,1]
      const clsIdx = TF.cast(TF.mod(flatIdx, nc), 'float32').expandDims(-1); // [B,k,1]
      const anchorIdx = TF.gather(oriIndex, TF.floorDiv(flatIdx, nc), 1, 1, 0); // [B,k]
      const selBoxes = TF.gather(boxes, anchorIdx, 1, 1, 0); // [B,k,4]
      return TF.concat([selBoxes, conf, clsIdx], -1); // [B,k,6]
    }
  }

  NS.head = { DFL, makeAnchors, dist2bbox, Detect, PREDICT_MAX_DET };
})(typeof window !== 'undefined' ? window : globalThis);
