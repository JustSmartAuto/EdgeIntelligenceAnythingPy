/* NanoDet-Plus 目标检测（移植自 reference/nanodet-plus-tfjs）
 * 依赖 nanodet-lib.js（window.__nanodet：ShuffleNetV2 + GhostPAN + SharedHead 构建器）
 * 本文件补齐：中心先验、目标分配、QFL + DFL + GIoU 损失、解码、NMS、训练循环。
 * 与现有 TrainingWeb 检测样本对接：{ data:Uint8 RGB, boxes:[{x,y,w,h,classId}] }（x,y,w,h 归一化）。
 */
(function () {
  "use strict";
  if (!window.tf) throw new Error("model-nanodet.js 需要先加载 tf.min.js");
  if (!window.__nanodet) throw new Error("model-nanodet.js 需要先加载 nanodet-lib.js");
  var TF = window.tf;
  var _lastParts = { qfl: 0, bbox: 0, dfl: 0 };

  function mulberry32(seed) {
    var t = seed >>> 0;
    return function () {
      t += 0x6d2b79f5;
      var r = t;
      r = Math.imul(r ^ (r >>> 15), r | 1);
      r ^= r + Math.imul(r ^ (r >>> 7), r | 61);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  }

  function defaultCfg(numClasses, inputSize) {
    return {
      inputSize: inputSize,
      channels: 3,
      numClasses: numClasses,
      backbone: { modelSize: "1.0x", outStages: [2, 3, 4], activation: "LeakyReLU" },
      fpn: {
        inChannels: [116, 232, 464], outChannels: 96, kernelSize: 5,
        numExtraLevel: 1, useDepthwise: true, activation: "LeakyReLU"
      },
      head: {
        numClasses: numClasses, inputSize: inputSize, featChannels: 96, stackedConvs: 2,
        kernelSize: 5, strides: [8, 16, 32, 64], regMax: 7, normType: "BN",
        topk: 13, iouFactor: 3.0, minK: 9, assignIouThr: 0.1,
        lossQflWeight: 0.5, lossDflWeight: 0.25, lossBboxWeight: 3.0, qflBeta: 2.0
      },
      // 顶层镜像字段，供分配器/损失直接读取
      regMax: 7, topk: 13, iouFactor: 3.0, minK: 9, assignIouThr: 0.1,
      lossQflWeight: 0.5, lossDflWeight: 0.25, lossBboxWeight: 3.0, qflBeta: 2.0,
      weightDecay: 0.0001, warmupSteps: 30, dynamicAssign: true, dynamicWarmupEpochs: 1, useEMA: true, emaDecay: 0.999, dynamicIouThr: 0.3,
      augment: { horizontalFlip: true, verticalFlip: false, brightness: 0.08, contrast: [0.85, 1.15] },
      scoreThr: 0.35, nmsIouThr: 0.6, maxResults: 100
    };
  }

  // 对齐 gen_priors：中心 (x+0.5)*stride，先验框尺寸 = stride
  function buildCenterPriors(cfg) {
    var size = cfg.inputSize;
    var strides = cfg.head.strides;
    var priors = [];
    for (var si = 0; si < strides.length; si++) {
      var stride = strides[si];
      var n = Math.ceil(size / stride);
      for (var y = 0; y < n; y++) {
        for (var x = 0; x < n; x++) {
          priors.push([(x + 0.5) * stride, (y + 0.5) * stride, stride, stride]);
        }
      }
    }
    return priors;
  }

  function computeIoU(a, b) {
    var ix1 = Math.max(a[0], b[0]), iy1 = Math.max(a[1], b[1]);
    var ix2 = Math.min(a[2], b[2]), iy2 = Math.min(a[3], b[3]);
    var iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1);
    var inter = iw * ih;
    var areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
    var areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
    var union = areaA + areaB - inter;
    return union > 0 ? inter / union : 0;
  }

  // 尺度感知的静态分配（对齐参考工程）：只把 GT 分给能覆盖目标的层
  function assignTargets(priors, gtsList, cfg) {
    var N = priors.length, C = cfg.numClasses;
    var topk = cfg.topk, iouFactor = cfg.iouFactor, regMax = cfg.regMax;
    var B = gtsList.length;
    var labels = new Int32Array(B * N).fill(C);
    var iouScores = new Float32Array(B * N);
    var bboxTargets = new Float32Array(B * N * 4);
    for (var bi = 0; bi < B; bi++) {
      var gts = gtsList[bi];
      if (!gts.length) continue;
      for (var gi = 0; gi < gts.length; gi++) {
        var g = gts[gi];
        var gw = g.x2 - g.x1, gh = g.y2 - g.y1;
        var maxSide = Math.max(gw, gh);
        var valid = [];
        for (var i = 0; i < N; i++) {
          var s = priors[i][2];
          if (s > maxSide) continue;
          var cx = priors[i][0], cy = priors[i][1];
          if (cx < g.x1 || cx > g.x2 || cy < g.y1 || cy > g.y2) continue;
          var dl = (cx - g.x1) / s, dt = (cy - g.y1) / s, dr = (g.x2 - cx) / s, db = (g.y2 - cy) / s;
          if (Math.max(dl, dt, dr, db) > regMax) continue;
          valid.push(i);
        }
        if (!valid.length) continue;
        var ious = valid.map(function (pi) {
          var st = priors[pi][2];
          var vb = [priors[pi][0] - st / 2, priors[pi][1] - st / 2, priors[pi][0] + st / 2, priors[pi][1] + st / 2];
          return computeIoU(vb, [g.x1, g.y1, g.x2, g.y2]);
        });
        var sorted = ious.slice().sort(function (a, b) { return b - a; });
        var k = Math.min(topk, sorted.length);
        var sum = 0;
        for (var q = 0; q < k; q++) sum += sorted[q];
        var dynamicK = Math.max(cfg.minK || 1, Math.floor(sum));
        var order = valid.map(function (pi, a) { return { pi: pi, cost: iouFactor * (-Math.log(ious[a] + 1e-7)) }; })
          .sort(function (x, y) { return x.cost - y.cost; });
        var assigned = 0;
        for (var t = 0; t < order.length && assigned < dynamicK; t++) {
          var pi = order[t].pi;
          var iou = ious[valid.indexOf(pi)];
          if (iou < 0.02) continue;
          labels[bi * N + pi] = g.label;
          iouScores[bi * N + pi] = 0.8;
          bboxTargets[(bi * N + pi) * 4 + 0] = g.x1;
          bboxTargets[(bi * N + pi) * 4 + 1] = g.y1;
          bboxTargets[(bi * N + pi) * 4 + 2] = g.x2;
          bboxTargets[(bi * N + pi) * 4 + 3] = g.y2;
          assigned++;
        }
      }
    }
    return { labels: labels, iouScores: iouScores, bboxTargets: bboxTargets, numPriors: N, numClasses: C, batchSize: B };
  }

  // 从样本组装输入 [-1,1] 与 GT 角点；可选翻转/亮度/对比度增强
  function makeBatch(items, size, augment, rng) {
    var B = items.length, n = size * size * 3;
    var flat = new Float32Array(B * n);
    var gtsList = [];
    for (var bi = 0; bi < B; bi++) {
      var src = items[bi].data, base = bi * n;
      var flipH = !!(augment && augment.horizontalFlip && rng() < 0.5);
      var flipV = !!(augment && augment.verticalFlip && rng() < 0.5);
      var brightness = 1, contrast = 1;
      if (augment) {
        if (augment.brightness > 0) brightness = 1 + (rng() * 2 - 1) * augment.brightness;
        if (augment.contrast && augment.contrast[1] > augment.contrast[0]) {
          contrast = augment.contrast[0] + rng() * (augment.contrast[1] - augment.contrast[0]);
        }
      }
      for (var y = 0; y < size; y++) {
        for (var x = 0; x < size; x++) {
          var tx = flipH ? size - 1 - x : x;
          var ty = flipV ? size - 1 - y : y;
          var si = (y * size + x) * 3;
          var di = base + (ty * size + tx) * 3;
          for (var c = 0; c < 3; c++) {
            var v = (src[si + c] - 128) / 128;
            v = (v - 1.0) * contrast + 1.0;
            v *= brightness;
            flat[di + c] = Math.max(-1, Math.min(1, v));
          }
        }
      }
      var gts = (items[bi].boxes || []).map(function (b) {
        var x1 = (b.x - b.w / 2) * size, x2 = (b.x + b.w / 2) * size;
        var y1 = (b.y - b.h / 2) * size, y2 = (b.y + b.h / 2) * size;
        if (flipH) { var nx1 = size - x2, nx2 = size - x1; x1 = nx1; x2 = nx2; }
        if (flipV) { var ny1 = size - y2, ny2 = size - y1; y1 = ny1; y2 = ny2; }
        return { x1: x1, y1: y1, x2: x2, y2: y2, label: b.classId };
      });
      gtsList.push(gts);
    }
    return { xs: TF.tensor4d(flat, [B, size, size, 3]), gtsList: gtsList };
  }

  // 动态分配（对齐 Python DynamicSoftLabelAssigner）：用当前预测框 IoU 选择正样本并生成软标签
  function assignTargetsDynamic(priors, gtsList, predBoxesArr, cfg) {
    var N = priors.length, C = cfg.numClasses, topk = cfg.topk, iouFactor = cfg.iouFactor;
    var B = gtsList.length;
    var labels = new Int32Array(B * N).fill(C);
    var iouScores = new Float32Array(B * N);
    var bboxTargets = new Float32Array(B * N * 4);
    var iouThr = cfg.dynamicIouThr == null ? 0.3 : cfg.dynamicIouThr;
    for (var bi = 0; bi < B; bi++) {
      var gts = gtsList[bi];
      if (!gts.length) continue;
      var pBoxes = predBoxesArr[Math.min(bi, predBoxesArr.length - 1)];
      if (!pBoxes) continue;
      var valid = [];
      for (var i = 0; i < N; i++) {
        var cx = priors[i][0], cy = priors[i][1];
        for (var gi = 0; gi < gts.length; gi++) {
          var g0 = gts[gi];
          if (cx >= g0.x1 && cx <= g0.x2 && cy >= g0.y1 && cy <= g0.y2) { valid.push(i); break; }
        }
      }
      if (!valid.length) continue;
      var ious = valid.map(function (pi) {
        return gts.map(function (g) { return computeIoU(pBoxes[pi], [g.x1, g.y1, g.x2, g.y2]); });
      });
      var dynamicKs = [];
      for (var g = 0; g < gts.length; g++) {
        var col = ious.map(function (r) { return r[g]; }).sort(function (a, b) { return b - a; });
        var k = Math.min(topk, col.length), sum = 0;
        for (var q = 0; q < k; q++) sum += col[q];
        dynamicKs.push(Math.max(cfg.minK || 1, Math.floor(sum)));
      }
      var matched = {};
      for (var gg = 0; gg < gts.length; gg++) {
        var order = valid.map(function (pi, a) {
          return { pi: pi, cost: iouFactor * (-Math.log(ious[a][gg] + 1e-7)) };
        }).sort(function (x, y) { return x.cost - y.cost; });
        for (var t = 0; t < Math.min(dynamicKs[gg], order.length); t++) {
          var pi = order[t].pi;
          var iou = ious[valid.indexOf(pi)][gg];
          if (iou < iouThr) continue;
          var prev = matched[pi];
          if (!prev || iou > prev.iou) matched[pi] = { gt: gg, iou: iou };
        }
      }
      Object.keys(matched).forEach(function (key) {
        var pi2 = parseInt(key, 10), m = matched[key], g2 = gts[m.gt];
        labels[bi * N + pi2] = g2.label;
        iouScores[bi * N + pi2] = m.iou;
        bboxTargets[(bi * N + pi2) * 4 + 0] = g2.x1;
        bboxTargets[(bi * N + pi2) * 4 + 1] = g2.y1;
        bboxTargets[(bi * N + pi2) * 4 + 2] = g2.x2;
        bboxTargets[(bi * N + pi2) * 4 + 3] = g2.y2;
      });
    }
    return { labels: labels, iouScores: iouScores, bboxTargets: bboxTargets, numPriors: N, numClasses: C, batchSize: B };
  }

  // 张量解码：preds -> 角点框 [B,N,4]（仅用于动态分配，不参与反传）
  function decodeBoxesTF(preds, priors, cfg) {
    return TF.tidy(function () {
      var B = preds.shape[0], N = preds.shape[1];
      var C = cfg.numClasses, regMax = cfg.regMax, regCh = 4 * (regMax + 1);
      var regPred = preds.slice([0, 0, C], [B, N, regCh]);
      var priorsT = TF.tensor2d(priors, [N, 4], "float32").reshape([1, N, 4]);
      var regSoftmax = TF.softmax(regPred.reshape([B, N, 4, regMax + 1]), 3);
      var project = TF.linspace(0, regMax, regMax + 1).reshape([1, 1, 1, regMax + 1]);
      var dis = regSoftmax.mul(project).sum(3).mul(priorsT.slice([0, 0, 2], [1, N, 1]));
      var pts = priorsT.slice([0, 0, 0], [1, N, 2]);
      var x1 = pts.sub(dis.slice([0, 0, 0], [B, N, 1]));
      var y1 = pts.sub(dis.slice([0, 0, 1], [B, N, 1]));
      var x2 = pts.add(dis.slice([0, 0, 2], [B, N, 1]));
      var y2 = pts.add(dis.slice([0, 0, 3], [B, N, 1]));
      return TF.concat([x1, y1, x2, y2], 2);
    });
  }

  // EMA：权重指数滑动平均
  function initEMA(model) {
    return model.weights.map(function (w) { return TF.variable(w.read().clone()); });
  }

  function updateEMA(emaVars, model, decay) {
    for (var i = 0; i < emaVars.length; i++) {
      var cur = model.weights[i].read();
      var next = emaVars[i].mul(decay).add(cur.mul(1 - decay));
      emaVars[i].assign(next);
      next.dispose();
    }
  }

  function applyWeights(model, values) {
    for (var i = 0; i < model.weights.length; i++) {
      var val = values[i];
      var t = (val && typeof val.read === "function") ? val.read() : val;
      model.weights[i].write(t);
    }
  }

  function snapshotWeights(model) {
    return model.weights.map(function (w) { return w.read().clone(); });
  }

  function giouLossNoTidy(pred, target) {
    var B = pred.shape[0], N = pred.shape[1], M = B * N;
    var lt = TF.maximum(pred.slice([0, 0, 0], [B, N, 2]), target.slice([0, 0, 0], [B, N, 2]));
    var rb = TF.minimum(pred.slice([0, 0, 2], [B, N, 2]), target.slice([0, 0, 2], [B, N, 2]));
    var wh = rb.sub(lt).clipByValue(0, Infinity);
    var overlap = wh.slice([0, 0, 0], [B, N, 1]).reshape([M]).mul(wh.slice([0, 0, 1], [B, N, 1]).reshape([M]));
    var ap = pred.slice([0, 0, 2], [B, N, 1]).sub(pred.slice([0, 0, 0], [B, N, 1])).reshape([M])
      .mul(pred.slice([0, 0, 3], [B, N, 1]).sub(pred.slice([0, 0, 1], [B, N, 1])).reshape([M]));
    var ag = target.slice([0, 0, 2], [B, N, 1]).sub(target.slice([0, 0, 0], [B, N, 1])).reshape([M])
      .mul(target.slice([0, 0, 3], [B, N, 1]).sub(target.slice([0, 0, 1], [B, N, 1])).reshape([M]));
    var union = ap.add(ag).sub(overlap).maximum(1e-6);
    var ious = overlap.div(union);
    var eLt = TF.minimum(pred.slice([0, 0, 0], [B, N, 2]), target.slice([0, 0, 0], [B, N, 2]));
    var eRb = TF.maximum(pred.slice([0, 0, 2], [B, N, 2]), target.slice([0, 0, 2], [B, N, 2]));
    var eWh = eRb.sub(eLt).clipByValue(0, Infinity);
    var eArea = eWh.slice([0, 0, 0], [B, N, 1]).reshape([M])
      .mul(eWh.slice([0, 0, 1], [B, N, 1]).reshape([M])).maximum(1e-6);
    var gious = ious.sub(eArea.sub(union).div(eArea));
    return TF.ones([M]).sub(gious).reshape([B, N]);
  }

  // QFL + DFL + GIoU（对齐参考工程 batchLoss）
  function batchLoss(preds, targets, priors, cfg) {
    var C = cfg.numClasses, regMax = cfg.regMax, regCh = 4 * (regMax + 1);
    var B = preds.shape[0], N = preds.shape[1];
    var priorsT = TF.tensor2d(priors, [N, 4], "float32");
    var project = TF.linspace(0, regMax, regMax + 1).reshape([1, 1, 1, regMax + 1]);
    var labelsT = TF.tensor2d(targets.labels, [B, N], "int32");
    var iouT = TF.tensor2d(targets.iouScores, [B, N], "float32");
    var bboxT = TF.tensor2d(targets.bboxTargets, [B, N * 4], "float32").reshape([B, N, 4]);

    var clsPred = preds.slice([0, 0, 0], [B, N, C]);
    var regPred = preds.slice([0, 0, C], [B, N, regCh]);

    var posMask = TF.cast(TF.less(labelsT, C), "float32");
    var numPos = posMask.sum().maximum(1);

    var regSoftmax = TF.softmax(regPred.reshape([B, N, 4, regMax + 1]), 3);
    var disPred = regSoftmax.mul(project).sum(3);
    var disPredScaled = disPred.mul(priorsT.slice([0, 2], [N, 1]).reshape([1, N, 1]));
    var pts = priorsT.slice([0, 0], [N, 2]).reshape([1, N, 2]);
    var decoded = TF.concat([
      pts.sub(disPredScaled.slice([0, 0, 0], [B, N, 2])),
      pts.add(disPredScaled.slice([0, 0, 2], [B, N, 2]))
    ], 2);

    var predSigmoid = TF.sigmoid(clsPred);
    var onehot = TF.oneHot(labelsT, C).cast("float32");
    var eps = 1e-7;
    var logP = TF.log(predSigmoid.add(eps));
    var log1mp = TF.log(TF.sub(1, predSigmoid).add(eps));
    var negChan = log1mp.neg();
    var negChanMask = TF.sub(1, onehot);
    var qflNeg = negChan.mul(predSigmoid.pow(cfg.qflBeta)).mul(negChanMask).sum(2);
    var predAtLabel = predSigmoid.mul(onehot).sum(2);
    var scaleFactor = iouT.sub(predAtLabel).abs().pow(cfg.qflBeta);
    var posChan = logP.mul(iouT.reshape([B, N, 1])).add(log1mp.mul(TF.sub(1, iouT).reshape([B, N, 1]))).neg()
      .mul(onehot).sum(2);
    var qflPos = posChan.mul(scaleFactor).mul(posMask);
    var numNegChan = negChanMask.sum().maximum(1);
    var lossQfl = qflNeg.sum().div(numNegChan).add(qflPos.sum().div(numPos)).mul(cfg.lossQflWeight);

    var distTarget = TF.concat([
      pts.sub(bboxT.slice([0, 0, 0], [B, N, 2])),
      bboxT.slice([0, 0, 2], [B, N, 2]).sub(pts)
    ], 2).div(priorsT.slice([0, 2], [N, 1]).reshape([1, N, 1])).clipByValue(0, regMax - 0.1);

    var left = distTarget.floor().cast("int32");
    var right = left.add(1).cast("int32");
    var weightLeft = TF.cast(right, "float32").sub(distTarget);
    var weightRight = distTarget.sub(TF.cast(left, "float32"));
    var onehotLeft = TF.oneHot(left.reshape([-1]), regMax + 1).cast("float32").reshape([B, N, 4, regMax + 1]);
    var onehotRight = TF.oneHot(right.reshape([-1]), regMax + 1).cast("float32").reshape([B, N, 4, regMax + 1]);
    var logSoftmax = TF.log(regSoftmax.add(1e-9));
    var ceLeft = logSoftmax.mul(onehotLeft).sum(3).neg();
    var ceRight = logSoftmax.mul(onehotRight).sum(3).neg();
    var dfl = ceLeft.mul(weightLeft).add(ceRight.mul(weightRight)).sum(2)
      .mul(posMask).sum().div(numPos.mul(4).maximum(1)).mul(cfg.lossDflWeight);

    var clsSigmoid = TF.sigmoid(clsPred);
    var weightPerPrior = clsSigmoid.max(2).reshape([B, N, 1]).mul(posMask.reshape([B, N, 1]));
    var gAll = giouLossNoTidy(decoded, bboxT);
    var lossBbox = gAll.mul(weightPerPrior.reshape([B, N])).sum()
      .div(weightPerPrior.sum().maximum(1)).mul(cfg.lossBboxWeight);

    var total = lossQfl.add(lossBbox).add(dfl);
    try {
      _lastParts = { qfl: lossQfl.dataSync()[0], bbox: lossBbox.dataSync()[0], dfl: dfl.dataSync()[0] };
    } catch (e) { /* 忽略 */ }
    return total;
  }

  function softmaxProbs(arr, offset, count) {
    var maxv = -Infinity, i;
    for (i = 0; i < count; i++) if (arr[offset + i] > maxv) maxv = arr[offset + i];
    var sum = 0, probs = new Array(count);
    for (i = 0; i < count; i++) { probs[i] = Math.exp(arr[offset + i] - maxv); sum += probs[i]; }
    for (i = 0; i < count; i++) probs[i] /= sum;
    return probs;
  }

  function decodePreds(arr, priors, cfg, scoreThr, iouThr) {
    var C = cfg.numClasses, regMax = cfg.regMax, regCh = 4 * (regMax + 1);
    var N = priors.length;
    var out = [];
    for (var i = 0; i < N; i++) {
      var row = arr[i];
      var best = 0, bestS = row[0];
      for (var c = 1; c < C; c++) if (row[c] > bestS) { bestS = row[c]; best = c; }
      var score = 1 / (1 + Math.exp(-bestS));
      if (score < scoreThr) continue;
      var cx = priors[i][0], cy = priors[i][1], stride = priors[i][2];
      var dist = [0, 0, 0, 0];
      for (var side = 0; side < 4; side++) {
        var probs = softmaxProbs(row, C + side * (regMax + 1), regMax + 1);
        var exp = 0;
        for (var k = 0; k <= regMax; k++) exp += k * probs[k];
        dist[side] = exp * stride;
      }
      var x1 = cx - dist[0], y1 = cy - dist[1], x2 = cx + dist[2], y2 = cy + dist[3];
      out.push({ classId: best, score: score, x: x1, y: y1, w: x2 - x1, h: y2 - y1 });
    }
    return nms(out, iouThr || 0.6);
  }

  function nms(boxes, iouThr) {
    var sorted = boxes.slice().sort(function (a, b) { return b.score - a.score; });
    var keep = [];
    sorted.forEach(function (b) {
      for (var i = 0; i < keep.length; i++) {
        if (keep[i].classId === b.classId &&
            Metrics.iouBox(keep[i], b) >= iouThr) return;
      }
      keep.push(b);
    });
    return keep;
  }

  function build(classCount, opts) {
    opts = opts || {};
    var size = opts.inputSize || 160;
    var cfg = defaultCfg(classCount, size);
    var res = window.__nanodet.buildNanoDetPlus(cfg, { forTraining: false });
    var model = res.model;
    model.__nanodetCfg = cfg;
    model.__nanodetPriors = buildCenterPriors(cfg);
    return model;
  }

  async function evaluate(model, samples, opts) {
    var cfg = model.__nanodetCfg, priors = model.__nanodetPriors;
    var size = cfg.inputSize;
    var preds = [], truths = [], batch = 8;
    for (var i = 0; i < samples.length; i += batch) {
      var chunk = samples.slice(i, i + batch);
      var made = makeBatch(chunk, size, null, null);
      var out = model.predict(made.xs);
      var arr = out.arraySync();
      out.dispose(); made.xs.dispose();
      for (var k = 0; k < chunk.length; k++) {
        var dets = decodePreds(arr[k], priors, cfg, (opts && opts.threshold) || cfg.scoreThr, cfg.nmsIouThr);
        preds.push(dets.map(function (d) {
          return { classId: d.classId, score: d.score, box: { x: d.x / size, y: d.y / size, w: d.w / size, h: d.h / size } };
        }));
        truths.push((chunk[k].boxes || []).map(function (b) {
          return { classId: b.classId, box: { x: b.x - b.w / 2, y: b.y - b.h / 2, w: b.w, h: b.h } };
        }));
      }
      await TF.nextFrame();
    }
    var mAP = Metrics.mapAtIoU(preds, truths, cfg.numClasses, 0.5);
    var boxCount = 0;
    truths.forEach(function (t) { boxCount += t.length; });
    return { mAP50: mAP, count: samples.length, boxCount: boxCount };
  }

  async function train(model, trainSamples, valSamples, opts, cb) {
    opts = opts || {}; cb = cb || {};
    var cfg = model.__nanodetCfg, priors = model.__nanodetPriors;
    var size = cfg.inputSize;
    var epochs = Math.max(1, opts.epochs | 0), batch = Math.max(1, opts.batch | 0);
    var startEpoch = opts.startEpoch || 0;
    var history = opts.history || [];
    var baseLr = opts.lr || 0.0015;
    var wd = cfg.weightDecay || 0;
    var stepsPerEpoch = Math.ceil(trainSamples.length / batch);
    var totalSteps = Math.max(1, epochs * stepsPerEpoch);
    var warmup = cfg.warmupSteps || 0;
    var optimizer = TF.train.adam(baseLr);
    var augment = opts.augment === undefined ? cfg.augment : opts.augment;
    var step = 0;
    var best = -1, badEpochs = 0;
    if (history.length) {
      for (var ri = 0; ri < history.length; ri++) {
        var rv = history[ri].valMAP50;
        if (typeof rv === "number" && !isNaN(rv)) {
          if (rv > best + 1e-4) { best = rv; badEpochs = 0; } else badEpochs++;
        }
      }
    }
    var useDynamic = cfg.dynamicAssign !== false;
    var dynamicWarmupEpochs = cfg.dynamicWarmupEpochs == null ? 1 : cfg.dynamicWarmupEpochs;
    var emaVars = cfg.useEMA === false ? null : initEMA(model);
    var emaDecay = cfg.emaDecay || 0.999;

    for (var ep = startEpoch; ep < startEpoch + epochs; ep++) {
      var rng = mulberry32((opts.seed || 1234) + ep);
      var order = trainSamples.slice();
      for (var oi = order.length - 1; oi > 0; oi--) {
        var oj = Math.floor(rng() * (oi + 1)), tmp = order[oi]; order[oi] = order[oj]; order[oj] = tmp;
      }
      var lossSum = 0, batches = 0;
      for (var bi = 0; bi < order.length; bi += batch) {
        if (opts.isStop && opts.isStop()) {
          cb.onLog && cb.onLog("已暂停：完成 " + (ep - startEpoch) + " 个 epoch");
          if (emaVars) { emaVars.forEach(function (v) { v.dispose(); }); emaVars = null; }
          return { paused: true, history: history };
        }
        await (opts.onYield ? opts.onYield() : TF.nextFrame());
        var chunk = order.slice(bi, bi + batch);
        var made = makeBatch(chunk, size, augment, rng);
        var targets;
        if (useDynamic && (ep - startEpoch) >= dynamicWarmupEpochs) {
          var raw = model.predict(made.xs);
          if (Array.isArray(raw)) raw = raw[0];
          var boxesT = decodeBoxesTF(raw, priors, cfg);
          var predBoxesArr = boxesT.arraySync();
          raw.dispose(); boxesT.dispose();
          targets = assignTargetsDynamic(priors, made.gtsList, predBoxesArr, cfg);
          var posCount = 0;
          for (var ti = 0; ti < targets.labels.length; ti++) if (targets.labels[ti] < cfg.numClasses) posCount++;
          if (posCount === 0 && made.gtsList.some(function (g) { return g.length > 0; })) {
            targets = assignTargets(priors, made.gtsList, cfg);
          }
        } else {
          targets = assignTargets(priors, made.gtsList, cfg);
        }
        var lr = baseLr * (step < warmup ? (step + 1) / warmup : (1 + Math.cos(Math.PI * (step / totalSteps))) / 2);
        optimizer.learningRate = lr;

        var lg = TF.variableGrads(function () {
          return TF.tidy(function () {
            var out = model.apply(made.xs, { training: true });
            if (Array.isArray(out)) out = out[0];
            return batchLoss(out, targets, priors, cfg);
          });
        });
        var grads = lg.grads;
        var clip = cfg.gradClip || 0;
        if (clip > 0) {
          var sq = 0;
          for (var gn in grads) sq += TF.sum(TF.square(grads[gn])).dataSync()[0];
          var norm = Math.sqrt(sq);
          if (norm > clip) {
            var scale = clip / (norm + 1e-6);
            for (var gk in grads) { var g2 = grads[gk].mul(scale); grads[gk].dispose(); grads[gk] = g2; }
          }
        }
        optimizer.applyGradients(grads);
        if (wd > 0) {
          var weights = model.trainableWeights;
          for (var wi = 0; wi < weights.length; wi++) {
            var w = weights[wi];
            if (w.shape.length < 2) continue;
            var v = w.read(), shrunk = v.sub(v.mul(lr * wd));
            w.write(shrunk); shrunk.dispose();
          }
        }
        if (emaVars) updateEMA(emaVars, model, emaDecay);
        var lv = lg.value.dataSync()[0];
        lossSum += lv * chunk.length;
        lg.value.dispose();
        for (var dk in grads) grads[dk].dispose();
        made.xs.dispose();
        batches++; step++;
        if (cb.onBatch) cb.onBatch(ep + 1, Math.min(bi + chunk.length, order.length), order.length, lossSum / (batches * batch), _lastParts);
      }

      var val, rec;
      if (emaVars) {
        var backup = snapshotWeights(model);
        applyWeights(model, emaVars);
        try {
          val = await evaluate(model, valSamples, { threshold: cfg.scoreThr });
          rec = { epoch: ep + 1, loss: batches ? lossSum / (batches * batch) : 0, valMAP50: val.mAP50 };
          history.push(rec);
          if (cb.onPreview) await cb.onPreview(rec, val);
        } finally {
          applyWeights(model, backup);
          backup.forEach(function (t) { t.dispose(); });
        }
      } else {
        val = await evaluate(model, valSamples, { threshold: cfg.scoreThr });
        rec = { epoch: ep + 1, loss: batches ? lossSum / (batches * batch) : 0, valMAP50: val.mAP50 };
        history.push(rec);
        if (cb.onPreview) await cb.onPreview(rec, val);
      }
      cb.onEpoch && cb.onEpoch(rec, val);
      if (val.mAP50 > best + 1e-4) { best = val.mAP50; badEpochs = 0; }
      else {
        badEpochs++;
        if (opts.patience > 0 && badEpochs >= opts.patience) {
          cb.onLog && cb.onLog("早停：mAP@0.5 " + opts.patience + " 轮未提升");
          break;
        }
      }
      await TF.nextFrame();
    }
    if (emaVars) {
      applyWeights(model, emaVars);
      emaVars.forEach(function (v) { v.dispose(); });
      cb.onLog && cb.onLog("EMA 权重已写回模型，导出使用平滑权重");
    }
    cb.onFinish && cb.onFinish(history);
    return { paused: false, history: history };
  }

  function upsampleBilinear(src, n, size) {
    var out = new Float32Array(size * size);
    for (var y = 0; y < size; y++) {
      var sy = (y + 0.5) * n / size - 0.5;
      var y0 = Math.max(0, Math.floor(sy)), y1 = Math.min(n - 1, y0 + 1), fy = Math.max(0, sy - y0);
      for (var x = 0; x < size; x++) {
        var sx = (x + 0.5) * n / size - 0.5;
        var x0 = Math.max(0, Math.floor(sx)), x1 = Math.min(n - 1, x0 + 1), fx = Math.max(0, sx - x0);
        var v00 = src[y0 * n + x0], v01 = src[y0 * n + x1];
        var v10 = src[y1 * n + x0], v11 = src[y1 * n + x1];
        out[y * size + x] = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
      }
    }
    return out;
  }

  /** 单图多尺度类别响应，返回普通数组，供训练热力图预览使用 */
  function preview(model, sample) {
    var cfg = model.__nanodetCfg, priors = model.__nanodetPriors;
    var size = cfg.inputSize, C = cfg.numClasses, strides = cfg.head.strides;
    var made = makeBatch([sample], size, null, null);
    var out = model.predict(made.xs);
    var arr = out.arraySync()[0];
    out.dispose();
    made.xs.dispose();

    var maps = {};
    for (var si = 0; si < strides.length; si++) {
      var n = Math.ceil(size / strides[si]);
      maps[strides[si]] = { n: n, values: new Float32Array(n * n) };
    }
    for (var i = 0; i < priors.length; i++) {
      var stride = priors[i][2], m = maps[stride];
      if (!m) continue;
      var xi = Math.min(m.n - 1, Math.max(0, Math.floor(priors[i][0] / stride)));
      var yi = Math.min(m.n - 1, Math.max(0, Math.floor(priors[i][1] / stride)));
      var row = arr[i], best = row[0];
      for (var c = 1; c < C; c++) if (row[c] > best) best = row[c];
      var score = 1 / (1 + Math.exp(-best));
      var mi = yi * m.n + xi;
      if (score > m.values[mi]) m.values[mi] = score;
    }

    var values = new Float32Array(size * size);
    for (var s2 = 0; s2 < strides.length; s2++) {
      var map = maps[strides[s2]];
      var up = upsampleBilinear(map.values, map.n, size);
      for (var p = 0; p < values.length; p++) if (up[p] > values[p]) values[p] = up[p];
    }

    var dets = decodePreds(arr, priors, cfg, cfg.scoreThr, cfg.nmsIouThr);
    var predictions = dets.map(function (d) {
      return { classId: d.classId, score: d.score, x: d.x / size, y: d.y / size, w: d.w / size, h: d.h / size };
    });
    return { width: size, height: size, values: values, predictions: predictions };
  }

  async function predict(model, bitmap, opts) {
    opts = opts || {};
    var cfg = model.__nanodetCfg || defaultCfg((opts.classes || []).length, opts.inputSize || 160);
    var priors = model.__nanodetPriors || buildCenterPriors(cfg);
    var size = cfg.inputSize;
    var data = DataLoader.toUint8(bitmap, size);
    var made = makeBatch([{ data: data, boxes: [] }], size, null, null);
    var out = model.predict(made.xs);
    var arr = out.arraySync();
    out.dispose(); made.xs.dispose();
    var dets = decodePreds(arr[0], priors, cfg, (opts && opts.threshold) || cfg.scoreThr, cfg.nmsIouThr);
    var classes = (opts && opts.classes) || [];
    return dets.slice(0, cfg.maxResults).map(function (d) {
      return {
        classId: d.classId,
        className: classes[d.classId] || ("C" + d.classId),
        score: d.score,
        box: {
          x: d.x * bitmap.width / size, y: d.y * bitmap.height / size,
          w: d.w * bitmap.width / size, h: d.h * bitmap.height / size
        }
      };
    });
  }

  function abToBase64(buffer) {
    var bytes = new Uint8Array(buffer), binary = "", chunk = 0x8000;
    for (var i = 0; i < bytes.length; i += chunk) binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    return btoa(binary);
  }
  function strToBase64(text) { return btoa(unescape(encodeURIComponent(text))); }

  async function save(model) {
    var saved = null;
    await model.save(tf.io.withSaveHandler(function (artifacts) {
      saved = artifacts;
      return Promise.resolve({ modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON" } });
    }));
    if (!saved) throw new Error("模型保存失败");
    var modelJson = {
      format: "layers-model",
      generatedBy: "tfjs 4.22.0",
      convertedBy: null,
      modelTopology: saved.modelTopology,
      weightsManifest: [{ paths: ["weights.bin"], weights: saved.weightSpecs }]
    };
    return [
      { name: "model.json", base64: strToBase64(JSON.stringify(modelJson)) },
      { name: "weights.bin", base64: abToBase64(saved.weightData) }
    ];
  }

  window.NanodetModel = {
    build: build,
    train: train,
    evaluate: evaluate,
    predict: predict,
    preview: preview,
    save: save,
    buildCenterPriors: buildCenterPriors,
    decodePreds: decodePreds,
    defaultCfg: defaultCfg
  };
})();
