/* 本地图片、目录与 JSON 标注 → TensorFlow.js 训练样本 */
(function () {
  "use strict";

  var IMAGE_RE = /\.(jpe?g|png|webp|bmp)$/i;
  function fileName(file) { return file.webkitRelativePath || file.name; }
  function baseName(path) { return String(path).replace(/\\/g, "/").split("/").pop(); }
  function withoutExt(path) { return baseName(path).replace(/\.[^.]+$/, ""); }
  function clamp01(v) { return Math.max(0, Math.min(1, v)); }

  function shuffle(arr, seed) {
    var s = seed || 20261202;
    function rnd() {
      s |= 0; s = (s + 0x6D2B79F5) | 0;
      var t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    for (var i = arr.length - 1; i > 0; i--) {
      var j = Math.floor(rnd() * (i + 1)), t = arr[i]; arr[i] = arr[j]; arr[j] = t;
    }
    return arr;
  }

  function loadBitmap(file) {
    if (typeof createImageBitmap === "function") return createImageBitmap(file);
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file), img = new Image();
      img.onload = function () { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = function () { URL.revokeObjectURL(url); reject(new Error("图片解码失败：" + file.name)); };
      img.src = url;
    });
  }

  function toUint8(source, size) {
    var canvas = document.createElement("canvas"); canvas.width = canvas.height = size;
    var ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(source, 0, 0, size, size);
    var img = ctx.getImageData(0, 0, size, size).data;
    var out = new Uint8Array(size * size * 3);
    for (var i = 0, j = 0; i < img.length; i += 4) {
      out[j++] = img[i]; out[j++] = img[i + 1]; out[j++] = img[i + 2];
    }
    return out;
  }

  function buildClassifySamples(files) {
    var images = Array.from(files).filter(function (f) { return IMAGE_RE.test(f.name); });
    var names = [];
    images.forEach(function (f) {
      var parts = fileName(f).replace(/\\/g, "/").split("/");
      var label = parts.length > 1 ? parts[parts.length - 2] : "未分类";
      if (names.indexOf(label) < 0) names.push(label);
    });
    names.sort();
    var counts = names.map(function () { return 0; });
    var samples = images.map(function (f) {
      var parts = fileName(f).replace(/\\/g, "/").split("/");
      var label = parts.length > 1 ? parts[parts.length - 2] : "未分类";
      var idx = names.indexOf(label); counts[idx]++;
      return { file: f, name: fileName(f), label: label, labelIndex: idx };
    });
    return { classes: names, samples: samples, counts: counts, usable: names.length >= 2 && samples.length >= 4 };
  }

  function annotationFileOf(ann, files) {
    var target = ann.file || ann.name || ann.image || ann.imageName;
    if (!target) return null;
    var base = baseName(target);
    return files.filter(function (f) { return fileName(f) === target || f.name === base; })[0] || null;
  }

  function shapeBox(s) {
    if (s.box) {
      var b = s.box;
      if (Array.isArray(b)) return { x1: +b[0], y1: +b[1], x2: +b[2], y2: +b[3] };
      return { x1: +b.x, y1: +b.y, x2: +b.x + +b.w, y2: +b.y + +b.h };
    }
    var pts = s.points || [];
    if (String(s.shapeType || "").toLowerCase() === "circle" && !Array.isArray(pts[0]))
      return { x1: +pts[0] - +pts[2], y1: +pts[1] - +pts[2], x2: +pts[0] + +pts[2], y2: +pts[1] + +pts[2] };
    var xs = [], ys = [];
    pts.forEach(function (p) { if (Array.isArray(p)) { xs.push(+p[0]); ys.push(+p[1]); } });
    if (xs.length < 2) return null;
    return { x1: Math.min.apply(null, xs), y1: Math.min.apply(null, ys), x2: Math.max.apply(null, xs), y2: Math.max.apply(null, ys) };
  }

  function classNames(annotations, tool) {
    var names = [];
    annotations.forEach(function (a) {
      (a.shapes || []).forEach(function (s) {
        var actual = s.tool || (String(s.shapeType).toLowerCase() === "polygon" && tool === "segment" ? "segment" : "locate");
        if (actual === tool && s.label && names.indexOf(s.label) < 0) names.push(s.label);
      });
    });
    return names.sort();
  }

  function buildDetectSamples(files, annotations) {
    var names = classNames(annotations, "locate"), counts = names.map(function () { return 0; });
    var samples = [], imagesWithBoxes = 0, ignored = 0;
    annotations.forEach(function (a) {
      var file = annotationFileOf(a, files); if (!file) { ignored++; return; }
      var boxes = [];
      (a.shapes || []).forEach(function (s) {
        if ((s.tool || "locate") !== "locate") return;
        var ci = names.indexOf(s.label), b = shapeBox(s); if (ci < 0 || !b) return;
        var x1 = clamp01(b.x1 / a.width), y1 = clamp01(b.y1 / a.height);
        var x2 = clamp01(b.x2 / a.width), y2 = clamp01(b.y2 / a.height);
        if (x2 <= x1 || y2 <= y1) return;
        boxes.push({ x: (x1 + x2) / 2, y: (y1 + y2) / 2, w: x2 - x1, h: y2 - y1, classId: ci });
        counts[ci]++;
      });
      if (boxes.length) imagesWithBoxes++;
      samples.push({ file: file, name: fileName(file), width: a.width, height: a.height, boxes: boxes });
    });
    return { classes: names, samples: samples, counts: counts, ignored: ignored, imagesWithBoxes: imagesWithBoxes, usable: names.length > 0 && imagesWithBoxes >= 4 };
  }

  function rasterizeMask(polys, imgW, imgH, size) {
    var canvas = document.createElement("canvas"); canvas.width = canvas.height = size;
    var ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, size, size); ctx.fillStyle = "#fff";
    polys.forEach(function (pts) {
      if (!pts || pts.length < 3) return;
      ctx.beginPath();
      pts.forEach(function (p, i) {
        var x = +p[0] * size / imgW, y = +p[1] * size / imgH;
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.closePath(); ctx.fill();
    });
    var data = ctx.getImageData(0, 0, size, size).data, mask = new Uint8Array(size * size), fg = 0;
    for (var i = 0; i < mask.length; i++) { mask[i] = data[i * 4] > 127 ? 1 : 0; fg += mask[i]; }
    return { mask: mask, fgRatio: fg / mask.length };
  }

  function buildSegmentSamples(files, annotations, size) {
    var names = classNames(annotations, "segment"), samples = [], positive = 0, skipped = 0;
    annotations.forEach(function (a) {
      var file = annotationFileOf(a, files); if (!file) { skipped++; return; }
      var polys = (a.shapes || []).filter(function (s) {
        return s.tool === "segment" && Array.isArray(s.points) && s.points.length >= 3;
      }).map(function (s) { return s.points; });
      if (!polys.length) { skipped++; return; }
      var info = rasterizeMask(polys, a.width, a.height, size);
      if (info.fgRatio < 0.0001) { skipped++; return; }
      positive++;
      samples.push({ file: file, name: fileName(file), width: a.width, height: a.height, polys: polys, mask: info.mask, fgRatio: info.fgRatio });
    });
    return { classes: names, samples: samples, positive: positive, skipped: skipped, usable: positive >= 4 };
  }

  async function decodeSamples(samples, size, onProgress, isStopped) {
    var out = [];
    for (var i = 0; i < samples.length; i++) {
      if (isStopped && isStopped()) break;
      try {
        var bmp = await loadBitmap(samples[i].file);
        samples[i].data = toUint8(bmp, size);
        if (bmp.close) bmp.close();
        out.push(samples[i]);
      } catch (e) { console.warn(e); }
      if (onProgress) onProgress(i + 1, samples.length);
      await tf.nextFrame();
    }
    return out;
  }

  function stratifiedSplit(samples, ratio, seed) {
    var buckets = {}, train = [], val = [];
    samples.forEach(function (s) { (buckets[s.labelIndex] = buckets[s.labelIndex] || []).push(s); });
    Object.keys(buckets).forEach(function (k) {
      var a = shuffle(buckets[k], seed + +k), n = a.length > 1 ? Math.max(1, Math.round(a.length * ratio)) : 0;
      val = val.concat(a.slice(0, n)); train = train.concat(a.slice(n));
    });
    return { train: shuffle(train, seed + 1), val: shuffle(val, seed + 2) };
  }

  function sampleKey(s) { return s.splitKey || s.name || ""; }

  function finalizeSplit(train, val, mode, testRatio, seed) {
    return {
      train: train,
      val: val,
      trainKeys: train.map(sampleKey),
      testKeys: val.map(sampleKey),
      mode: mode,
      testRatio: testRatio,
      seed: seed
    };
  }

  /**
   * 统一的训练集/测试集划分入口。
   * options: { mode: auto|ratio|manual, testRatio, seed, task, trainIds: Set }
   * - auto/ratio：分类按类别分层，其他任务按固定种子打乱后按比例切分。
   * - manual：trainIds 中的 splitKey 进入训练集，其余进入测试集。
   */
  function splitSamples(samples, options) {
    options = options || {};
    var mode = options.mode || "auto";
    var task = options.task || "";
    var testRatio = typeof options.testRatio === "number" ? options.testRatio : 0.2;
    if (mode === "auto") testRatio = 0.2;
    var seed = options.seed || 20261202;
    samples = samples || [];

    if (mode === "manual") {
      var ids = options.trainIds;
      if (!ids || typeof ids.has !== "function") throw new Error("手动划分缺少勾选结果");
      for (var i = 0; i < samples.length; i++) {
        if (!samples[i].splitKey) throw new Error("存在无法识别的样本身份，请重新加载数据集后再手动划分");
      }
      var train = samples.filter(function (s) { return ids.has(s.splitKey); });
      var val = samples.filter(function (s) { return !ids.has(s.splitKey); });
      return finalizeSplit(train, val, mode, testRatio, seed);
    }

    if (task === "classify") {
      var result = stratifiedSplit(samples.slice(), testRatio, seed);
      return finalizeSplit(result.train, result.val, mode, testRatio, seed);
    }

    var all = shuffle(samples.slice(), seed);
    var cut = Math.max(1, Math.round(all.length * (1 - testRatio)));
    var train = all.slice(0, cut);
    var val = all.slice(cut);
    if (!val.length && train.length > 1) val = train.splice(0, 1);
    return finalizeSplit(train, val, mode, testRatio, seed);
  }

  function makeBatchTensor(items, size) {
    return tf.tidy(function () {
      var flat = new Uint8Array(items.length * size * size * 3);
      items.forEach(function (s, i) { flat.set(s.data, i * size * size * 3); });
      return tf.tensor4d(flat, [items.length, size, size, 3]).toFloat().div(127.5).sub(1);
    });
  }
  function makeSegmentBatchTensor(items, size) {
    return tf.tidy(function () { return makeBatchTensor(items, size).add(1).mul(127.5).div(255); });
  }
  function makeLabelTensor(items, classCount) {
    return tf.tidy(function () { return tf.oneHot(tf.tensor1d(items.map(function (s) { return s.labelIndex; }), "int32"), classCount).toFloat(); });
  }
  function makeDetectLabelTensor(items, grid, classCount) {
    var ch = 5 + classCount, flat = new Float32Array(items.length * grid * grid * ch);
    items.forEach(function (s, bi) {
      (s.boxes || []).forEach(function (b) {
        var gx = Math.min(grid - 1, Math.floor(b.x * grid)), gy = Math.min(grid - 1, Math.floor(b.y * grid));
        var o = (bi * grid * grid + gy * grid + gx) * ch;
        flat[o] = 1; flat[o + 1] = clamp01(b.x * grid - gx); flat[o + 2] = clamp01(b.y * grid - gy);
        flat[o + 3] = b.w; flat[o + 4] = b.h; flat[o + 5 + b.classId] = 1;
      });
    });
    return tf.tensor4d(flat, [items.length, grid, grid, ch]);
  }
  function makeSegmentMaskTensor(items, size) {
    var flat = new Uint8Array(items.length * size * size);
    items.forEach(function (s, i) { flat.set(s.mask, i * size * size); });
    return tf.tidy(function () { return tf.tensor4d(flat, [items.length, size, size, 1]).toFloat(); });
  }

  window.DataLoader = { loadBitmap: loadBitmap, toUint8: toUint8, buildClassifySamples: buildClassifySamples, buildDetectSamples: buildDetectSamples, buildSegmentSamples: buildSegmentSamples, rasterizeMask: rasterizeMask, shapeBox: shapeBox, stratifiedSplit: stratifiedSplit, splitSamples: splitSamples, decodeSamples: decodeSamples, attachImages: decodeSamples, makeBatchTensor: makeBatchTensor, makeLabelTensor: makeLabelTensor, makeDetectLabelTensor: makeDetectLabelTensor, makeSegmentBatchTensor: makeSegmentBatchTensor, makeSegmentMaskTensor: makeSegmentMaskTensor, shuffle: shuffle, withoutExt: withoutExt };
})();
