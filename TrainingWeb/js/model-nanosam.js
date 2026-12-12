/* NanoSAM（MobileSAM）提示式分割封装
 * 依赖 js/nanosam/ 下的 ops / weights / tinyvit / prompt-encoder / mask-decoder / sam。
 * 用途：在分割训练页里用点/框提示生成掩码，并导出可直接参与 U-Net-lite 训练的多边形标注。
 */
(function () {
  "use strict";
  if (!window.tf) throw new Error("model-nanosam.js 需要先加载 tf.min.js");
  if (!window.NanoSAM || !window.NanoSAM.Sam) throw new Error("model-nanosam.js 需要先加载 js/nanosam/*.js");

  var TF = window.tf;
  var NS = window.NanoSAM;

  var state = {
    store: null,
    baseImageData: null,   // 原图 ImageData
    originalSize: null,    // [h, w]
    inputSize: null,       // [h, w]
    features: null,        // [1, 64, 64, 256]
    prompts: { points: [], box: null },
    last: null,            // { iou, K, best, maskData, area, size }
    imageName: "",
    encMs: 0,
    decMs: 0
  };

  function paramCount() { return state.store ? state.store.paramCount : 0; }
  function ready() { return !!(state.store && state.features); }

  async function ensureBackend() {
    try {
      if (TF.getBackend()) { await TF.ready(); return TF.getBackend(); }
    } catch (e) { /* 后端尚未初始化 */ }
    var prefer = ["webgpu", "webgl", "cpu"];
    for (var i = 0; i < prefer.length; i++) {
      try {
        await TF.setBackend(prefer[i]);
        await TF.ready();
        return TF.getBackend();
      } catch (e) { /* 尝试下一个后端 */ }
    }
    throw new Error("没有可用的 TF.js 后端");
  }

  async function loadFromUrl(baseUrl) {
    await ensureBackend();
    var store = await NS.loadWeightsFromUrl(baseUrl, "manifest.json", "weights.bin");
    state.store = store;
    return { paramCount: store.paramCount };
  }

  async function loadFromFiles(manifestFile, weightsFile) {
    await ensureBackend();
    if (!manifestFile || !weightsFile) throw new Error("请选择 manifest.json 与 weights.bin");
    var manifest = JSON.parse(await manifestFile.text());
    var buffer = await weightsFile.arrayBuffer();
    var store = new NS.WeightStore(manifest, buffer);
    state.store = store;
    return { paramCount: store.paramCount };
  }

  function drawToRgb(bitmap, width, height) {
    var canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    var ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0, width, height);
    return ctx.getImageData(0, 0, width, height);
  }

  async function setImage(bitmap, name) {
    await ensureBackend();
    if (!state.store) throw new Error("请先加载 NanoSAM 权重");
    if (state.features) { state.features.dispose(); state.features = null; }
    var w = bitmap.width || bitmap.naturalWidth;
    var h = bitmap.height || bitmap.naturalHeight;
    state.originalSize = [h, w];
    state.inputSize = NS.Sam.getPreprocessShape(h, w);
    state.imageName = name || "image";
    state.baseImageData = drawToRgb(bitmap, w, h);

    var scaled = drawToRgb(bitmap, state.inputSize[1], state.inputSize[0]);
    var pixels = new Uint8Array(state.inputSize[0] * state.inputSize[1] * 3);
    for (var i = 0, p = 0; i < scaled.data.length; i += 4, p += 3) {
      pixels[p] = scaled.data[i];
      pixels[p + 1] = scaled.data[i + 1];
      pixels[p + 2] = scaled.data[i + 2];
    }

    var t0 = performance.now();
    state.features = NS.Sam.encode(state.store, pixels, state.inputSize[0], state.inputSize[1]);
    await state.features.data();
    state.encMs = performance.now() - t0;
    resetPrompts();
    return { width: w, height: h, inputSize: state.inputSize, encMs: state.encMs };
  }

  function resetPrompts() {
    state.prompts = { points: [], box: null };
    state.last = null;
  }

  function predict(prompts) {
    if (!state.features) throw new Error("请先选择并编码图片");
    var p = prompts || state.prompts;
    state.prompts = { points: (p.points || []).slice(), box: p.box || null };
    if (!state.prompts.points.length && !state.prompts.box) {
      state.last = null;
      return null;
    }
    var t0 = performance.now();
    var res = NS.Sam.predict(state.store, state.features, {
      originalSize: state.originalSize,
      inputSize: state.inputSize,
      points: state.prompts.points,
      box: state.prompts.box,
      multimask: true
    });
    var iou = Array.from(res.iou.dataSync());
    var maskData = res.masks.dataSync();
    var K = iou.length;
    var best = iou.indexOf(Math.max.apply(null, iou));
    var area = 0;
    for (var i = 0; i < state.originalSize[0] * state.originalSize[1]; i++) area += maskData[i * K + best];
    state.decMs = performance.now() - t0;
    res.logits.dispose();
    res.masks.dispose();
    res.lowRes.dispose();
    res.iou.dispose();
    state.last = { iou: iou, K: K, best: best, maskData: maskData, area: area, size: state.originalSize[0] * state.originalSize[1] };
    return { iou: iou, best: best, K: K, area: area, ratio: area / state.last.size, decMs: state.decMs };
  }

  function bestMask() {
    if (!state.last) return null;
    var K = state.last.K, best = state.last.best;
    var mask = new Uint8Array(state.last.size);
    for (var i = 0; i < mask.length; i++) mask[i] = state.last.maskData[i * K + best] > 0.5 ? 1 : 0;
    return mask;
  }

  // ---------------- 掩码 -> 多边形（marching squares + RDP 简化） ----------------

  var EDGE = {
    0: [], 1: [[3, 0]], 2: [[0, 1]], 3: [[3, 1]], 4: [[1, 2]],
    5: [[3, 2], [0, 1]], 6: [[0, 2]], 7: [[3, 2]], 8: [[2, 3]],
    9: [[0, 2]], 10: [[0, 1], [2, 3]], 11: [[1, 2]], 12: [[1, 3]],
    13: [[0, 1]], 14: [[3, 0]], 15: []
  };

  function pointSegDist(p, a, b) {
    var dx = b[0] - a[0], dy = b[1] - a[1];
    if (dx === 0 && dy === 0) return Math.hypot(p[0] - a[0], p[1] - a[1]);
    var t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy);
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
  }

  function rdp(points, eps) {
    if (points.length < 3) return points;
    var maxD = 0, idx = 0;
    var a = points[0], b = points[points.length - 1];
    for (var i = 1; i < points.length - 1; i++) {
      var d = pointSegDist(points[i], a, b);
      if (d > maxD) { maxD = d; idx = i; }
    }
    if (maxD > eps) {
      var left = rdp(points.slice(0, idx + 1), eps);
      var right = rdp(points.slice(idx), eps);
      return left.slice(0, -1).concat(right);
    }
    return [a, b];
  }

  function simplifyClosed(points, eps) {
    if (points.length <= 4) return points;
    var far = -1, idx = 0;
    for (var i = 1; i < points.length; i++) {
      var d = Math.hypot(points[i][0] - points[0][0], points[i][1] - points[0][1]);
      if (d > far) { far = d; idx = i; }
    }
    var a = rdp(points.slice(0, idx + 1), eps);
    var b = rdp(points.slice(idx).concat([points[0]]), eps);
    return a.slice(0, -1).concat(b.slice(0, -1));
  }

  function polygonArea(points) {
    var s = 0;
    for (var i = 0; i < points.length; i++) {
      var j = (i + 1) % points.length;
      s += points[i][0] * points[j][1] - points[j][0] * points[i][1];
    }
    return Math.abs(s) / 2;
  }

  function maskToPolygons(opts) {
    opts = opts || {};
    var mask = opts.mask || bestMask();
    if (!mask) return [];
    var w = state.originalSize[1], h = state.originalSize[0];
    var eps = opts.epsilon == null ? Math.max(1, Math.min(w, h) * 0.002) : opts.epsilon;
    var minArea = opts.minArea == null ? Math.max(16, w * h * 0.0002) : opts.minArea;

    function at(x, y) {
      if (x < 0 || y < 0 || x >= w || y >= h) return 0;
      return mask[y * w + x] ? 1 : 0;
    }
    function key(p) { return p[0] + "," + p[1]; }

    var segs = [], adj = {};
    function addSeg(p, q) {
      var i = segs.length;
      segs.push([p, q]);
      (adj[key(p)] = adj[key(p)] || []).push(i);
      (adj[key(q)] = adj[key(q)] || []).push(i);
    }

    for (var y = -1; y < h; y++) {
      for (var x = -1; x < w; x++) {
        var a = at(x, y), b = at(x + 1, y), c = at(x + 1, y + 1), d = at(x, y + 1);
        var code = a | (b << 1) | (c << 2) | (d << 3);
        var pairs = EDGE[code];
        if (!pairs || !pairs.length) continue;
        var e = [
          [2 * x + 1, 2 * y],
          [2 * x + 2, 2 * y + 1],
          [2 * x + 1, 2 * y + 2],
          [2 * x, 2 * y + 1]
        ];
        for (var k = 0; k < pairs.length; k++) addSeg(e[pairs[k][0]], e[pairs[k][1]]);
      }
    }

    var used = new Array(segs.length);
    var out = [];
    for (var si = 0; si < segs.length; si++) {
      if (used[si]) continue;
      used[si] = true;
      var start = segs[si][0], cur = segs[si][1];
      var loop = [start, cur];
      while (key(cur) !== key(start)) {
        var cands = adj[key(cur)] || [];
        var next = -1;
        for (var ci = 0; ci < cands.length; ci++) {
          if (!used[cands[ci]]) { next = cands[ci]; break; }
        }
        if (next < 0) break;
        used[next] = true;
        var seg = segs[next];
        var nextPt = key(seg[0]) === key(cur) ? seg[1] : seg[0];
        loop.push(nextPt);
        cur = nextPt;
      }
      if (key(cur) !== key(start) || loop.length < 4) continue;
      var pts = loop.map(function (p) {
        return [
          Math.max(0, Math.min(w, p[0] / 2)),
          Math.max(0, Math.min(h, p[1] / 2))
        ];
      });
      if (pts.length > 1 && pts[0][0] === pts[pts.length - 1][0] && pts[0][1] === pts[pts.length - 1][1]) pts.pop();
      var simple = simplifyClosed(pts, eps);
      var area = polygonArea(simple);
      if (area >= minArea && simple.length >= 3) out.push({ points: simple, area: area });
    }
    out.sort(function (a, b) { return b.area - a.area; });
    return out;
  }

  function exportAnnotation(imageName, label) {
    if (!state.last) throw new Error("请先在图片上添加点或框提示");
    var polys = maskToPolygons({});
    var shapes = polys.map(function (p) {
      return {
        label: label || "nanosam",
        score: null,
        points: p.points,
        group_id: null,
        description: "",
        difficult: false,
        shape_type: "polygon",
        shapeType: "polygon",
        tool: "segment",
        flags: {},
        attributes: {}
      };
    });
    return [{
      file: imageName || state.imageName,
      width: state.originalSize[1],
      height: state.originalSize[0],
      shapes: shapes
    }];
  }

  function downloadBlob(blob, name) {
    var a = document.createElement("a");
    var url = URL.createObjectURL(blob);
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  function baseName(name) {
    return String(name || "image").replace(/\\/g, "/").split("/").pop().replace(/\.[^.]+$/, "") || "image";
  }

  function downloadAnnotation(label) {
    var base = baseName(state.imageName);
    var data = exportAnnotation(state.imageName, label);
    downloadBlob(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), base + ".json");
    return data;
  }

  function downloadMask() {
    var mask = bestMask();
    if (!mask) throw new Error("请先添加点或框提示");
    var w = state.originalSize[1], h = state.originalSize[0];
    var canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    var ctx = canvas.getContext("2d");
    var im = ctx.createImageData(w, h);
    for (var i = 0; i < mask.length; i++) {
      var v = mask[i] ? 255 : 0;
      im.data[i * 4] = v;
      im.data[i * 4 + 1] = v;
      im.data[i * 4 + 2] = v;
      im.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    canvas.toBlob(function (blob) {
      if (blob) downloadBlob(blob, baseName(state.imageName) + "_mask.png");
    }, "image/png");
  }

  function render(canvas) {
    if (!canvas || !state.baseImageData) return;
    var w = state.originalSize[1], h = state.originalSize[0];
    canvas.width = w;
    canvas.height = h;
    var ctx = canvas.getContext("2d");
    ctx.putImageData(new ImageData(new Uint8ClampedArray(state.baseImageData.data), w, h), 0, 0);
    if (state.last) {
      var mask = bestMask();
      var im = ctx.getImageData(0, 0, w, h);
      var px = im.data;
      for (var i = 0; i < mask.length; i++) {
        if (!mask[i]) continue;
        var p = i * 4;
        px[p] = Math.round(px[p] * 0.45 + 255 * 0.55);
        px[p + 1] = Math.round(px[p + 1] * 0.45 + 64 * 0.55);
        px[p + 2] = Math.round(px[p + 2] * 0.45 + 64 * 0.55);
      }
      ctx.putImageData(im, 0, 0);
    }
    ctx.lineWidth = 3;
    state.prompts.points.forEach(function (pt) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 0 ? "rgba(41,121,255,.9)" : "rgba(0,200,83,.9)";
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.stroke();
    });
    if (state.prompts.box) {
      var b = state.prompts.box;
      ctx.strokeStyle = "rgba(255,214,0,.95)";
      ctx.lineWidth = 3;
      ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    }
  }

  function releaseImage() {
    if (state.features) { state.features.dispose(); state.features = null; }
    state.baseImageData = null;
    state.originalSize = null;
    state.inputSize = null;
    state.last = null;
    state.prompts = { points: [], box: null };
  }

  window.NanoSAMTrainer = {
    loadFromUrl: loadFromUrl,
    loadFromFiles: loadFromFiles,
    setImage: setImage,
    predict: predict,
    resetPrompts: resetPrompts,
    maskToPolygons: maskToPolygons,
    exportAnnotation: exportAnnotation,
    downloadAnnotation: downloadAnnotation,
    downloadMask: downloadMask,
    render: render,
    releaseImage: releaseImage,
    ready: ready,
    paramCount: paramCount,
    state: state
  };
})();
