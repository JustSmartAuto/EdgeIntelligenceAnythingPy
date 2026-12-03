/* 分类指标：混淆矩阵、准确率、macro-F1、类别权重 */
(function () {
  "use strict";

  function confusion(pred, truth, classCount) {
    var m = [];
    for (var i = 0; i < classCount; i++)
      m.push(new Array(classCount).fill(0));
    for (var k = 0; k < truth.length; k++)
      m[truth[k]][pred[k]]++;
    return m;
  }

  function accuracy(matrix) {
    var total = 0, correct = 0;
    for (var i = 0; i < matrix.length; i++) {
      for (var j = 0; j < matrix[i].length; j++) {
        total += matrix[i][j];
        if (i === j) correct += matrix[i][j];
      }
    }
    return total ? correct / total : 0;
  }

  function macroF1(matrix) {
    var sum = 0, n = 0;
    for (var c = 0; c < matrix.length; c++) {
      var tp = matrix[c][c];
      var fp = 0, fn = 0;
      for (var i = 0; i < matrix.length; i++) {
        if (i !== c) { fp += matrix[i][c]; fn += matrix[c][i]; }
      }
      var p = tp + fp ? tp / (tp + fp) : 0;
      var r = tp + fn ? tp / (tp + fn) : 0;
      var f = p + r ? 2 * p * r / (p + r) : 0;
      sum += f; n++;
    }
    return n ? sum / n : 0;
  }

  /** 反比频次 → 归一化到均值 1 附近，clip [0.2, 5] */
  function classWeights(counts) {
    var total = 0;
    counts.forEach(function (c) { total += c; });
    if (!total)
      return counts.map(function () { return 1; });
    var raw = counts.map(function (c) { return c > 0 ? total / (counts.length * c) : 1; });
    var mean = raw.reduce(function (a, b) { return a + b; }, 0) / raw.length;
    return raw.map(function (w) {
      var v = w / mean;
      return Math.max(0.2, Math.min(5, v));
    });
  }

  function perClass(matrix, classes) {
    return classes.map(function (name, c) {
      var tp = matrix[c][c], fp = 0, fn = 0;
      for (var i = 0; i < matrix.length; i++) {
        if (i !== c) { fp += matrix[i][c]; fn += matrix[c][i]; }
      }
      var p = tp + fp ? tp / (tp + fp) : 0;
      var r = tp + fn ? tp / (tp + fn) : 0;
      return { name: name, precision: p, recall: r, f1: p + r ? 2 * p * r / (p + r) : 0, support: tp + fn };
    });
  }

  /** 归一化框 [x,y,w,h] → IoU */
  function iouBox(a, b) {
    var ax2 = a.x + a.w, ay2 = a.y + a.h;
    var bx2 = b.x + b.w, by2 = b.y + b.h;
    var ix1 = Math.max(a.x, b.x), iy1 = Math.max(a.y, b.y);
    var ix2 = Math.min(ax2, bx2), iy2 = Math.min(ay2, by2);
    var iw = ix2 - ix1, ih = iy2 - iy1;
    if (iw <= 0 || ih <= 0) return 0;
    var inter = iw * ih;
    var union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  /**
   * 检测 mAP@IoU（每图预测与真值贪心匹配，全点插值 AP，按类别平均）。
   * preds[i] = [{classId, score, box:{x,y,w,h}}]，truths[i] = [{classId, box}]
   */
  function mapAtIoU(preds, truths, classCount, iouThresh) {
    if (!classCount) return 0;
    var thr = iouThresh || 0.5;
    var apSum = 0, activeClasses = 0;
    for (var c = 0; c < classCount; c++) {
      var P = [], T = 0;
      for (var i = 0; i < truths.length; i++) {
        var tl = truths[i] || [];
        for (var ti = 0; ti < tl.length; ti++)
          if (tl[ti].classId === c) T++;
        var pl = preds[i] || [];
        for (var pi = 0; pi < pl.length; pi++)
          if (pl[pi].classId === c)
            P.push({ img: i, box: pl[pi].box, score: pl[pi].score });
      }
      if (!T) continue;
      activeClasses++;
      P.sort(function (a, b) { return b.score - a.score; });
      var matched = {};
      var tp = 0, fp = 0, prec = [], rec = [];
      for (var k = 0; k < P.length; k++) {
        var p = P[k];
        var bestTi = -1, bestIou = thr;
        var cand = truths[p.img] || [];
        for (var q = 0; q < cand.length; q++) {
          if (cand[q].classId !== c || matched[p.img + "_" + q]) continue;
          var iou = iouBox(p.box, cand[q].box);
          if (iou > bestIou) { bestIou = iou; bestTi = q; }
        }
        if (bestTi >= 0) { matched[p.img + "_" + bestTi] = 1; tp++; }
        else fp++;
        prec.push(tp / (tp + fp));
        rec.push(tp / T);
      }
      var ap = 0, prevR = 0;
      for (var m = 0; m < prec.length; m++) {
        var pmax = prec[m];
        for (var n = m + 1; n < prec.length; n++)
          if (prec[n] > pmax) pmax = prec[n];
        ap += pmax * (rec[m] - prevR);
        prevR = rec[m];
      }
      apSum += ap;
    }
    return activeClasses ? apSum / activeClasses : 0;
  }

  window.Metrics = {
    confusion: confusion,
    accuracy: accuracy,
    macroF1: macroF1,
    classWeights: classWeights,
    perClass: perClass,
    iouBox: iouBox,
    mapAtIoU: mapAtIoU
  };
})();
