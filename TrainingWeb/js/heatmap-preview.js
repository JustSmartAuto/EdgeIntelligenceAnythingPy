/* 测试样本 ROI 热力图：固定样本、任务适配、Grad-CAM 与概率图生成（只返回普通数组） */
(function () {
  "use strict";
  if (!window.tf) throw new Error("heatmap-preview.js 需要先加载 tf.min.js");

  function fnv1a(bytes) {
    var h = 2166136261;
    for (var i = 0; i < bytes.length; i++) {
      h ^= bytes[i];
      h = Math.imul(h, 16777619);
    }
    return (h >>> 0).toString(16).padStart(8, "0");
  }

  /** 稳定样本键：数据集样本优先使用 splitKey，本地文件追加内容哈希避免重名错图 */
  function keyOf(sample) {
    if (!sample) return "";
    if (sample.splitKey) return sample.splitKey;
    if (sample.__heatmapKey) return sample.__heatmapKey;
    var path = "";
    try {
      if (sample.file) path = sample.file.webkitRelativePath || sample.file.name || "";
    } catch (e) { /* 忽略 */ }
    if (!path) path = sample.name || "";
    var hash = sample.data ? fnv1a(sample.data) : "";
    sample.__heatmapKey = "file:" + path + (hash ? "#" + hash : "");
    return sample.__heatmapKey;
  }

  function findByKey(samples, key) {
    if (!key) return null;
    for (var i = 0; i < samples.length; i++) {
      if (keyOf(samples[i]) === key) return samples[i];
    }
    return null;
  }

  function sigmoid(v) { return 1 / (1 + Math.exp(-v)); }

  function argmax(arr) {
    var best = 0;
    for (var i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
    return best;
  }

  function softmax(arr) {
    var max = -Infinity, i;
    for (i = 0; i < arr.length; i++) if (arr[i] > max) max = arr[i];
    var sum = 0, out = new Float32Array(arr.length);
    for (i = 0; i < arr.length; i++) { out[i] = Math.exp(arr[i] - max); sum += out[i]; }
    for (i = 0; i < arr.length; i++) out[i] /= sum;
    return out;
  }

  function normalize(values) {
    var min = Infinity, max = -Infinity, i, v;
    for (i = 0; i < values.length; i++) {
      v = values[i];
      if (!isFinite(v)) throw new Error("热力图包含 NaN/Infinity");
      if (v < min) min = v;
      if (v > max) max = v;
    }
    var range = max - min;
    if (!(range > 1e-8)) return new Float32Array(values.length);
    var out = new Float32Array(values.length);
    for (i = 0; i < values.length; i++) out[i] = (values[i] - min) / range;
    return out;
  }

  function toClassifyInput(sample, size) {
    return DataLoader.makeBatchTensor([sample], size);
  }

  function toVitInput(sample, size) {
    var n = size * size * 3, out = new Float32Array(n);
    for (var i = 0; i < n; i++) out[i] = sample.data[i] / 255;
    return tf.tensor4d(out, [1, size, size, 3]);
  }

  function className(classes, idx) {
    return (classes && classes[idx] != null) ? classes[idx] : ("C" + idx);
  }

  function gtTextBox(sample, classes) {
    var boxes = sample.boxes || [];
    if (!boxes.length) return "目标：无框";
    var names = {};
    for (var i = 0; i < boxes.length; i++) {
      var n = className(classes, boxes[i].classId);
      names[n] = (names[n] || 0) + 1;
    }
    var parts = Object.keys(names).map(function (k) { return k + "×" + names[k]; });
    return "目标：" + boxes.length + " 框（" + parts.join("、") + "）";
  }

  function predTextBox(predictions, classes) {
    if (!predictions || !predictions.length) return "预测：无目标";
    var top = predictions[0];
    return "预测：" + predictions.length + " 框（最高 " + className(classes, top.classId) + " " + top.score.toFixed(2) + "）";
  }

  function boxesOfSample(sample) {
    return (sample.boxes || []).map(function (b) {
      return { classId: b.classId, x: b.x, y: b.y, w: b.w, h: b.h };
    });
  }

  // ---------- 分类 CNN：最后卷积层 Grad-CAM ----------
  function cnnGradCam(model, sample, size, targetIdx, classes) {
    var cache = model.__heatmapCnn;
    if (!cache) {
      var last = null;
      for (var i = 0; i < model.layers.length; i++) {
        var layer = model.layers[i];
        var cls = layer.getClassName ? layer.getClassName() : "";
        if (cls === "Conv2D" && layer.output && layer.output.shape && layer.output.shape.length === 4) last = layer;
      }
      if (!last) throw new Error("未找到可用于 Grad-CAM 的卷积层");
      var lastIndex = model.layers.indexOf(last);
      cache = {
        feature: tf.model({ inputs: model.inputs, outputs: last.output }),
        tail: model.layers.slice(lastIndex + 1)
      };
      model.__heatmapCnn = cache;
    }

    var data = tf.tidy(function () {
      var xs = toClassifyInput(sample, size);
      var feats = cache.feature.predict(xs);
      var gradFn = tf.grad(function (f) {
        var logits = f;
        for (var ti = 0; ti < cache.tail.length; ti++) logits = cache.tail[ti].apply(logits);
        return tf.sum(logits.slice([0, targetIdx], [1, 1]));
      });
      var grads = gradFn(feats);
      var grad = Array.isArray(grads) ? grads[0] : grads;
      var probs = model.predict(xs);
      return {
        act: feats.arraySync()[0],
        grad: grad.arraySync()[0],
        probs: Array.prototype.slice.call(probs.dataSync())
      };
    });

    var h = data.act.length, w = data.act[0].length, c = data.act[0][0].length;
    var weights = new Float32Array(c);
    for (var ch = 0; ch < c; ch++) {
      var sum = 0;
      for (var y = 0; y < h; y++) for (var x = 0; x < w; x++) sum += data.grad[y][x][ch];
      weights[ch] = sum / Math.max(1, h * w);
    }
    var values = new Float32Array(w * h);
    for (var yy = 0; yy < h; yy++) {
      for (var xx = 0; xx < w; xx++) {
        var v = 0;
        for (var k = 0; k < c; k++) v += weights[k] * data.act[yy][xx][k];
        values[yy * w + xx] = v > 0 ? v : 0;
      }
    }

    var probs = data.probs, predIdx = argmax(probs);
    return {
      kind: "relative",
      width: w,
      height: h,
      values: normalize(values),
      method: "CNN Grad-CAM",
      targetText: "目标：" + className(classes, targetIdx),
      predictionText: "预测：" + className(classes, predIdx) + " " + probs[predIdx].toFixed(2),
      gt: null,
      predictions: []
    };
  }

  // ---------- 分类 ViT：末层 Patch Token Grad-CAM ----------
  function vitGradCam(model, sample, size, targetIdx, classes) {
    var cache = model.__heatmapVit;
    if (!cache) {
      var norm = null;
      for (var i = 0; i < model.layers.length; i++) {
        var layer = model.layers[i];
        if (layer.name === "norm" && layer.output && layer.output.shape && layer.output.shape.length === 3) norm = layer;
      }
      if (!norm) throw new Error("未找到 ViT 末层 LayerNorm");
      var normIndex = model.layers.indexOf(norm);
      cache = {
        feature: tf.model({ inputs: model.inputs, outputs: norm.output }),
        tail: model.layers.slice(normIndex + 1)
      };
      model.__heatmapVit = cache;
    }

    var data = tf.tidy(function () {
      var xs = toVitInput(sample, size);
      var tokens = cache.feature.predict(xs);
      var gradFn = tf.grad(function (t) {
        var logits = t;
        for (var ti = 0; ti < cache.tail.length; ti++) logits = cache.tail[ti].apply(logits);
        return tf.sum(logits.slice([0, targetIdx], [1, 1]));
      });
      var grads = gradFn(tokens);
      var grad = Array.isArray(grads) ? grads[0] : grads;
      var logits = model.predict(xs);
      return {
        act: tokens.arraySync()[0],
        grad: grad.arraySync()[0],
        logits: Array.prototype.slice.call(logits.dataSync())
      };
    });

    var patch = data.act.length - 1;
    var grid = Math.round(Math.sqrt(patch));
    if (grid * grid !== patch) throw new Error("ViT patch 数无法还原为方阵");
    var dim = data.act[0].length;
    var weights = new Float32Array(dim);
    for (var d = 0; d < dim; d++) {
      var sum = 0;
      for (var t = 1; t <= patch; t++) sum += data.grad[t][d];
      weights[d] = sum / patch;
    }
    var values = new Float32Array(patch);
    for (var p = 1; p <= patch; p++) {
      var v = 0;
      for (var k = 0; k < dim; k++) v += weights[k] * data.act[p][k];
      values[p - 1] = v > 0 ? v : 0;
    }

    var probs = softmax(data.logits), predIdx = argmax(probs);
    return {
      kind: "relative",
      width: grid,
      height: grid,
      values: normalize(values),
      method: "ViT Token Grad-CAM",
      targetText: "目标：" + className(classes, targetIdx),
      predictionText: "预测：" + className(classes, predIdx) + " " + probs[predIdx].toFixed(2),
      gt: null,
      predictions: []
    };
  }

  // ---------- 定位 Grid-CNN：objectness 概率 ----------
  function gridHeatmap(model, sample, size, classCount, classes) {
    var xs = DataLoader.makeBatchTensor([sample], size);
    var out = model.predict(xs);
    var raw = out.arraySync()[0];
    out.dispose();
    xs.dispose();
    var grid = raw.length;
    var values = new Float32Array(grid * grid);
    for (var y = 0; y < grid; y++) {
      for (var x = 0; x < grid; x++) values[y * grid + x] = sigmoid(raw[y][x][0]);
    }
    var dets = DetectModel.decodeGrid(raw, { grid: grid, classCount: classCount, threshold: 0.4 });
    var predictions = dets.map(function (d) {
      return { classId: d.classId, score: d.score, x: d.x, y: d.y, w: d.w, h: d.h };
    }).sort(function (a, b) { return b.score - a.score; });
    return {
      kind: "probability",
      width: grid,
      height: grid,
      values: values,
      method: "Grid Objectness",
      targetText: gtTextBox(sample, classes),
      predictionText: predTextBox(predictions, classes),
      gt: { boxes: boxesOfSample(sample) },
      predictions: predictions
    };
  }

  // ---------- 定位 NanoDet：多尺度类别响应 ----------
  function nanodetHeatmap(model, sample, classes) {
    if (!window.NanodetModel || !NanodetModel.preview) throw new Error("NanoDet 预览适配不可用");
    var pv = NanodetModel.preview(model, sample);
    var predictions = (pv.predictions || []).slice().sort(function (a, b) { return b.score - a.score; });
    return {
      kind: "probability",
      width: pv.width,
      height: pv.height,
      values: pv.values,
      method: "NanoDet 类别响应",
      targetText: gtTextBox(sample, classes),
      predictionText: predTextBox(predictions, classes),
      gt: { boxes: boxesOfSample(sample) },
      predictions: predictions
    };
  }

  // ---------- 分割 U-Net-lite：前景概率 ----------
  function segmentHeatmap(model, sample, size) {
    var xs = DataLoader.makeSegmentBatchTensor([sample], size);
    var out = model.predict(xs);
    var probs = tf.sigmoid(out);
    var arr = probs.dataSync();
    var values = new Float32Array(arr.length);
    var bad = false, predFg = 0, tp = 0, fp = 0, fn = 0;
    for (var i = 0; i < arr.length; i++) {
      var v = arr[i];
      if (!isFinite(v)) { bad = true; break; }
      values[i] = v;
      var pv = v >= 0.5 ? 1 : 0;
      var tv = sample.mask && sample.mask[i] ? 1 : 0;
      predFg += pv;
      if (pv && tv) tp++;
      else if (pv) fp++;
      else if (tv) fn++;
    }
    probs.dispose();
    out.dispose();
    xs.dispose();
    if (bad) throw new Error("分割输出包含 NaN/Infinity");
    var truthFg = 0;
    if (sample.mask) for (var m = 0; m < sample.mask.length; m++) truthFg += sample.mask[m] ? 1 : 0;
    var dice = (2 * tp + fp + fn) ? (2 * tp) / (2 * tp + fp + fn) : 0;
    return {
      kind: "probability",
      width: size,
      height: size,
      values: values,
      method: "U-Net 前景概率",
      targetText: "目标前景：" + (truthFg * 100 / (size * size)).toFixed(1) + "%",
      predictionText: "预测前景：" + (predFg * 100 / (size * size)).toFixed(1) + "% · 单图 Dice " + dice.toFixed(3),
      gt: sample.mask ? { mask: sample.mask, size: size } : null,
      predictions: []
    };
  }

  async function compute(opts) {
    opts = opts || {};
    var model = opts.model, sample = opts.sample;
    if (!model || !sample || !sample.data) throw new Error("模型或测试样本尚未就绪");
    var task = opts.task || "classify";
    var size = opts.inputSize || Math.round(Math.sqrt(sample.data.length / 3));
    var classes = opts.classes || [];
    if (task === "classify") {
      var arch = opts.arch || "cnn";
      var targetIdx = typeof sample.labelIndex === "number" ? sample.labelIndex : 0;
      return arch === "vit" ? vitGradCam(model, sample, size, targetIdx, classes) : cnnGradCam(model, sample, size, targetIdx, classes);
    }
    if (task === "locate") {
      return (opts.detArch === "nanodet")
        ? nanodetHeatmap(model, sample, classes)
        : gridHeatmap(model, sample, size, classes.length, classes);
    }
    if (task === "segment") return segmentHeatmap(model, sample, size);
    throw new Error("当前任务不支持热力图预览");
  }

  window.HeatmapPreview = {
    keyOf: keyOf,
    findByKey: findByKey,
    compute: compute
  };
})();
