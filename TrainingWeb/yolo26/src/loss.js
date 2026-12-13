// loss.js —— YOLO26 分类 / 定位 / 语义分割的损失、后处理与指标
(function (global) {
  'use strict';
  const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
  if (!TF) throw new Error('loss.js 需要全局 tf');
  const NS = global.YOLO26;

  const EPS = 1e-7;

  // ---------------- 分类 ----------------
  function classificationLoss(logits, labels, nc, smooth) {
    smooth = smooth == null ? 0.1 : smooth;
    return TF.tidy(function () {
      const oneHot = TF.oneHot(labels, nc).toFloat();
      const target = oneHot.mul(1 - smooth).add(smooth / nc);
      const logp = TF.logSoftmax(logits);
      return TF.mean(TF.sum(target.mul(logp).neg(), -1));
    });
  }

  // ---------------- 语义分割 ----------------
  function segmentationLoss(logits, masks, size) {
    return TF.tidy(function () {
      const shape = logits.shape;      // [B,h,w,nc]
      const B = shape[0], h = shape[1], w = shape[2], nc = shape[3];
      const lab = TF.image.resizeNearestNeighbor(
        masks.toFloat(), [h, w]
      ).squeeze(-1).toInt();
      const flat = lab.reshape([B * h * w]);
      const valid = TF.cast(TF.logicalAnd(TF.greaterEqual(flat, 0), TF.less(flat, nc)), 'float32');
      const safe = TF.clipByValue(flat, 0, nc - 1);
      const oneHot = TF.oneHot(safe, nc).toFloat();
      const logp = TF.logSoftmax(logits.reshape([B * h * w, nc]));
      const ce = TF.sum(oneHot.mul(logp).neg(), -1);
      return TF.sum(ce.mul(valid)).div(TF.sum(valid).maximum(1));
    });
  }

  // ---------------- 定位 ----------------
  // 生成每层 anchor 中心（像素坐标），与 head.makeAnchors 对齐
  function anchorCenters(feats, strides) {
    const out = [];
    for (let i = 0; i < feats.length; i++) {
      const h = feats[i].shape[1], w = feats[i].shape[2], s = strides[i];
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) out.push([(x + 0.5) * s, (y + 0.5) * s]);
      }
    }
    return out;
  }

  function iouXYXY(a, b) {
    const ix1 = Math.max(a[0], b[0]), iy1 = Math.max(a[1], b[1]);
    const ix2 = Math.min(a[2], b[2]), iy2 = Math.min(a[3], b[3]);
    const iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1);
    const inter = iw * ih;
    const aa = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
    const bb = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
    return inter / Math.max(EPS, aa + bb - inter);
  }

  function ciouTensor(pred, target) {
    return TF.tidy(function () {
      const x1 = TF.slice(pred, [0, 0], [-1, 1]);
      const y1 = TF.slice(pred, [0, 1], [-1, 1]);
      const x2 = TF.slice(pred, [0, 2], [-1, 1]);
      const y2 = TF.slice(pred, [0, 3], [-1, 1]);
      const tx1 = TF.slice(target, [0, 0], [-1, 1]);
      const ty1 = TF.slice(target, [0, 1], [-1, 1]);
      const tx2 = TF.slice(target, [0, 2], [-1, 1]);
      const ty2 = TF.slice(target, [0, 3], [-1, 1]);
      const w = TF.maximum(x2.sub(x1), 1);
      const h = TF.maximum(y2.sub(y1), 1);
      const tw = TF.maximum(tx2.sub(tx1), 1);
      const th = TF.maximum(ty2.sub(ty1), 1);
      const interW = TF.maximum(TF.minimum(x2, tx2).sub(TF.maximum(x1, tx1)), 0);
      const interH = TF.maximum(TF.minimum(y2, ty2).sub(TF.maximum(y1, ty1)), 0);
      const inter = interW.mul(interH);
      const union = w.mul(h).add(tw.mul(th)).sub(inter).add(EPS);
      const iou = inter.div(union);
      const cx = x1.add(x2).mul(0.5), cy = y1.add(y2).mul(0.5);
      const tcx = tx1.add(tx2).mul(0.5), tcy = ty1.add(ty2).mul(0.5);
      const rho2 = cx.sub(tcx).square().add(cy.sub(tcy).square());
      const cw = TF.maximum(TF.maximum(x2, tx2).sub(TF.minimum(x1, tx1)), 1);
      const ch = TF.maximum(TF.maximum(y2, ty2).sub(TF.minimum(y1, ty1)), 1);
      const c2 = cw.square().add(ch.square()).add(EPS);
      const v = w.div(h).atan().sub(tw.div(th).atan()).square().mul(4 / (Math.PI * Math.PI));
      const alpha = v.div(TF.sub(1, iou).add(v).add(EPS));
      return TF.sub(1, iou).add(rho2.div(c2)).add(alpha.mul(v));
    });
  }

  /**
   * 检测损失：one2one 分支 + IoU top-k 分配 + BCE + CIoU。
   * feats: 每层 [B,H,W,C]；headOut: {boxes:[B,4,N], scores:[B,nc,N]}。
   */
  function detectionLoss(detect, feats, headOut, targets, nc) {
    const decoded = detect.decodeHead(headOut, feats);
    const boxes = decoded.boxes;          // [B,4,N]，像素坐标
    const logits = decoded.logits;        // [B,nc,N]
    const B = boxes.shape[0], N = boxes.shape[2];
    const boxData = boxes.transpose([0, 2, 1]).dataSync(); // [B,N,4]
    const centers = anchorCenters(feats, detect.stride);
    const NC = nc;
    const tBox = new Float32Array(B * N * 4);
    const tCls = new Float32Array(B * N * NC);
    const pos = new Float32Array(B * N);
    let nPos = 0;
    const TOPK = 10;
    for (let b = 0; b < B; b++) {
      const gts = targets[b] || [];
      const assigned = new Uint8Array(N);
      for (const gt of gts) {
        const gx1 = gt.x * 1, gy1 = gt.y * 1; // 目标已是像素坐标
        const gx2 = (gt.x + gt.w), gy2 = (gt.y + gt.h);
        const gb = [gx1, gy1, gx2, gy2];
        const cand = [];
        for (let i = 0; i < N; i++) {
          const o = (b * N + i) * 4;
          const iou = iouXYXY([boxData[o], boxData[o + 1], boxData[o + 2], boxData[o + 3]], gb);
          const cx = centers[i][0], cy = centers[i][1];
          const inside = cx >= gx1 && cx <= gx2 && cy >= gy1 && cy <= gy2;
          if (iou > 0.02 || inside) cand.push([iou, i]);
        }
        cand.sort((a, c) => c[0] - a[0]);
        const picked = cand.slice(0, TOPK);
        for (const item of picked) {
          const i = item[1];
          if (assigned[i]) continue;
          assigned[i] = 1;
          const o = (b * N + i) * 4;
          tBox[o] = gx1; tBox[o + 1] = gy1; tBox[o + 2] = gx2; tBox[o + 3] = gy2;
          const cbase = (b * N + i) * NC;
          tCls[cbase + gt.classId] = 1;
          pos[b * N + i] = 1;
          nPos++;
        }
      }
    }
    // 负样本的框目标设置为预测框自身，使 CIoU 为 0，避免无效框产生 NaN
    for (let b = 0; b < B; b++) {
      for (let i = 0; i < N; i++) {
        if (pos[b * N + i]) continue;
        const o = (b * N + i) * 4;
        tBox[o] = boxData[o]; tBox[o + 1] = boxData[o + 1];
        tBox[o + 2] = boxData[o + 2]; tBox[o + 3] = boxData[o + 3];
      }
    }
    const tBoxT = TF.tensor3d(tBox, [B, N, 4]);
    const tClsT = TF.tensor3d(tCls, [B, N, NC]);
    const posT = TF.tensor2d(pos, [B, N]);
    const logitsT = logits.transpose([0, 2, 1]); // [B,N,nc]
    const ciou = ciouTensor(boxes.transpose([0, 2, 1]).reshape([B * N, 4]), tBoxT.reshape([B * N, 4]))
      .reshape([B, N]);
    const lossCls = TF.tidy(function () {
      const bce = TF.maximum(logitsT, 0).sub(logitsT.mul(tClsT))
        .add(TF.log(TF.exp(TF.neg(TF.abs(logitsT))).add(1)));
      const weight = posT.add(TF.sub(1, posT).mul(0.1)).expandDims(-1);
      return TF.sum(bce.mul(weight)).div(Math.max(1, nPos));
    });
    const lossBox = TF.tidy(function () {
      return TF.sum(ciou.mul(posT)).div(Math.max(1, nPos));
    });
    const loss = TF.tidy(function () {
      return lossCls.mul(1.0).add(lossBox.mul(5.0));
    });
    [tBoxT, tClsT, posT, logitsT, ciou, lossCls, lossBox].forEach(function (t) { try { t.dispose(); } catch (e) {} });
    return { loss: loss, numPos: nPos };
  }

  // ---------------- 后处理 / 指标 ----------------
  function nms(boxes, scores, iouThreshold) {
    const order = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
    const keep = [];
    const suppressed = new Uint8Array(boxes.length);
    for (const item of order) {
      const i = item[1];
      if (suppressed[i]) continue;
      keep.push(i);
      for (let j = 0; j < boxes.length; j++) {
        if (j === i || suppressed[j]) continue;
        if (iouXYXY(boxes[i], boxes[j]) > (iouThreshold == null ? 0.5 : iouThreshold)) suppressed[j] = 1;
      }
    }
    return keep;
  }

  // out: [B,k,6]（xyxy, conf, cls），返回每张图的检测框
  function decodeDetections(out, confThreshold) {
    const data = out.dataSync();
    const B = out.shape[0], k = out.shape[1];
    const result = [];
    for (let b = 0; b < B; b++) {
      const byClass = {};
      for (let i = 0; i < k; i++) {
        const o = (b * k + i) * 6;
        const conf = data[o + 4], cls = Math.round(data[o + 5]);
        if (conf < (confThreshold == null ? 0.25 : confThreshold)) continue;
        (byClass[cls] = byClass[cls] || []).push({
          box: [data[o], data[o + 1], data[o + 2], data[o + 3]], score: conf, classId: cls,
        });
      }
      const dets = [];
      Object.keys(byClass).forEach(function (cls) {
        const arr = byClass[cls];
        const keep = nms(arr.map((x) => x.box), arr.map((x) => x.score), 0.5);
        keep.forEach(function (i) { dets.push(arr[i]); });
      });
      result.push(dets.sort((a, c) => c.score - a.score));
    }
    return result;
  }

  function computeAP(preds, gts, nc, iouThreshold) {
    const aps = [];
    for (let c = 0; c < nc; c++) {
      const all = [];
      let gtCount = 0;
      for (let b = 0; b < gts.length; b++) {
        const g = (gts[b] || []).filter((x) => x.classId === c);
        gtCount += g.length;
        const used = new Uint8Array(g.length);
        (preds[b] || []).filter((p) => p.classId === c).forEach(function (p) {
          let best = -1, bestIou = 0;
          for (let i = 0; i < g.length; i++) {
            const iou = iouXYXY(p.box, [g[i].x, g[i].y, g[i].x + g[i].w, g[i].y + g[i].h]);
            if (iou > bestIou) { bestIou = iou; best = i; }
          }
          all.push({ score: p.score, tp: best >= 0 && bestIou >= (iouThreshold || 0.5) && !used[best] });
          if (all[all.length - 1].tp) used[best] = 1;
        });
      }
      if (!gtCount) { aps.push(0); continue; }
      all.sort((a, b) => b.score - a.score);
      let tp = 0, fp = 0, prec = [], rec = [];
      all.forEach(function (x) {
        if (x.tp) tp++; else fp++;
        prec.push(tp / (tp + fp));
        rec.push(tp / gtCount);
      });
      let ap = 0;
      for (let r = 0; r <= 10; r++) {
        const target = r / 10;
        let p = 0;
        for (let i = 0; i < rec.length; i++) if (rec[i] >= target) p = Math.max(p, prec[i]);
        ap += p / 11;
      }
      aps.push(ap);
    }
    return aps.reduce((a, b) => a + b, 0) / Math.max(1, aps.length);
  }

  function segMetrics(logits, masks, nc) {
    const pred = logits.argMax(-1).dataSync();
    const lab = masks.dataSync();
    const inter = new Float64Array(nc), uni = new Float64Array(nc);
    let correct = 0;
    for (let i = 0; i < lab.length; i++) {
      const p = pred[i], t = lab[i];
      if (p === t) correct++;
      if (p >= 0 && p < nc) uni[p]++;
      if (t >= 0 && t < nc) uni[t]++;
      if (p === t && t >= 0 && t < nc) inter[t]++;
    }
    let miou = 0;
    for (let c = 0; c < nc; c++) miou += inter[c] / Math.max(1, uni[c] - inter[c]);
    return { acc: correct / Math.max(1, lab.length), miou: miou / nc };
  }

  NS.loss = {
    classificationLoss, segmentationLoss, detectionLoss,
    decodeDetections, computeAP, segMetrics, nms, iouXYXY, anchorCenters,
  };
})(typeof window !== 'undefined' ? window : globalThis);
