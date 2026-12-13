// NanoSAM 分割微调：冻结 TinyViT 图像编码器，训练 PromptEncoder + MaskDecoder
// 参考 NanoSAM 的蒸馏/适配思路，在浏览器内用带多边形标注的分割数据做提示式微调。
/* global tf, NanoSAM, NanoSAMApp, DataLoader, DatasetSource */
(function () {
  'use strict';

  var LOW = 256;                 // MaskDecoder 输出 256x256
  var MASK_SIZE = 1024;          // SAM 输入画布
  var IMG_RE = /\.(jpe?g|png|webp|bmp)$/i;
  var PALETTE = ['#ef4444', '#3b82f6', '#10b981', '#f59e0b', '#a855f7', '#ec4899'];

  var state = {
    instances: [], train: [], val: [],
    cache: new Map(),            // imageKey -> {tensor, width, height, inputSize}
    store: null,                 // 当前权重表（推理用）
    trainStore: null,            // 可训练的 PromptEncoder + MaskDecoder
    optimizer: null,
    running: false, paused: false, stop: false,
    epochs: 2, lr: 0.0001, loss: 0, step: 0,
    classes: [], demo: false,
  };

  function $(id) { return document.getElementById(id); }
  function log(msg, cls) {
    var el = $('train-log');
    if (!el) return;
    var line = document.createElement('div');
    if (cls) line.className = cls;
    line.textContent = msg;
    el.appendChild(line);
    el.scrollTop = el.scrollHeight;
  }
  function status(text, ok) {
    var el = $('train-status');
    if (!el) return;
    el.textContent = text;
    el.className = ok === true ? 'ok' : ok === false ? 'bad' : '';
  }
  function progress(v, label) {
    if ($('train-progress')) $('train-progress').style.width = Math.max(0, Math.min(1, v)) * 100 + '%';
    if (label && $('train-progress-text')) $('train-progress-text').textContent = label;
  }
  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  function yieldFrame() {
    return new Promise(function (resolve) {
      var done = false;
      var timer = setTimeout(function () { if (!done) { done = true; resolve(); } }, 40);
      tf.nextFrame().then(function () { if (!done) { done = true; clearTimeout(timer); resolve(); } });
    });
  }
  function baseName(p) { return String(p || '').replace(/\\/g, '/').split('/').pop(); }
  function extLess(n) { return String(n).replace(/\.[^.]+$/, ''); }
  function isImage(f) { return IMG_RE.test(f.name || ''); }
  function notify(type, data) {
    if (window.parent === window) return;
    try { window.parent.postMessage(Object.assign({ type: type, tool: 'nanosam' }, data || {}), '*'); } catch (e) {}
  }

  // ---------------- 数据 ----------------
  function polygonOfShape(s) {
    if (Array.isArray(s.points) && s.points.length >= 3 && Array.isArray(s.points[0])) {
      return s.points.map(function (p) { return [+p[0], +p[1]]; });
    }
    if (s.box) {
      var b = s.box;
      if (Array.isArray(b)) return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]];
      return [[b.x, b.y], [b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [b.x, b.y + b.h]];
    }
    var pts = s.points || [];
    if (pts.length >= 3 && !Array.isArray(pts[0])) {
      var c = pts, r = c[2];
      var out = [];
      for (var i = 0; i < 24; i++) {
        var a = Math.PI * 2 * i / 24;
        out.push([c[0] + Math.cos(a) * r, c[1] + Math.sin(a) * r]);
      }
      return out;
    }
    return null;
  }

  function bbox(poly) {
    var xs = poly.map(function (p) { return p[0]; });
    var ys = poly.map(function (p) { return p[1]; });
    return [Math.min.apply(null, xs), Math.min.apply(null, ys), Math.max.apply(null, xs), Math.max.apply(null, ys)];
  }

  function addInstances(source, width, height, shapes, keyPrefix) {
    var added = 0;
    (shapes || []).forEach(function (s) {
      var poly = polygonOfShape(s);
      if (!poly) return;
      var bb = bbox(poly);
      if (bb[2] - bb[0] < 2 || bb[3] - bb[1] < 2) return;
      state.instances.push({
        key: keyPrefix + ':' + added,
        imageKey: keyPrefix,
        source: source, width: width, height: height,
        polygon: poly, box: bb, label: s.label || 'object',
      });
      if (s.label && state.classes.indexOf(s.label) < 0) state.classes.push(s.label);
      added++;
    });
  }

  async function collectLocal(files) {
    var images = Array.from(files || []).filter(isImage);
    var jsonByBase = {};
    Array.from(files || []).filter(function (f) { return /\.json$/i.test(f.name); }).forEach(function (f) {
      jsonByBase[extLess(baseName(f.name))] = f;
    });
    for (var i = 0; i < images.length; i++) {
      var img = images[i];
      var jf = jsonByBase[extLess(baseName(img.name))];
      if (!jf) continue;
      var obj;
      try { obj = JSON.parse(await jf.text()); } catch (e) { continue; }
      var w = +(obj.imageWidth || obj.width || 0), h = +(obj.imageHeight || obj.height || 0);
      if (!w || !h) {
        var bmp = await DataLoader.loadBitmap(img);
        w = bmp.width; h = bmp.height;
        if (bmp.close) bmp.close();
      }
      addInstances(img, w, h, obj.shapes, baseName(img.name));
    }
    if (!state.instances.length) throw new Error('未找到带多边形/矩形标注的图片（需要同名 JSON）');
  }

  async function collectDataset(ds) {
    var loaded = await DatasetSource.load(ds, 'segment', function (done, total, phase) {
      progress(done / Math.max(1, total), phase + ' ' + done + '/' + total);
    });
    var byName = {};
    Array.from(loaded.files || []).filter(isImage).forEach(function (f) { byName[baseName(f.name)] = f; });
    (loaded.annotations || []).forEach(function (a) {
      var f = byName[baseName(a.file || a.name)] || byName[baseName(a.name)];
      if (!f) return;
      addInstances(f, a.width, a.height, a.shapes, baseName(f.name));
    });
    if (!state.instances.length) throw new Error('数据集中没有可用的分割标注');
  }

  function demoData() {
    state.instances = []; state.classes = ['演示目标'];
    for (var i = 0; i < 6; i++) {
      var W = 480, H = 480;
      var canvas = document.createElement('canvas');
      canvas.width = W; canvas.height = H;
      var ctx = canvas.getContext('2d');
      ctx.fillStyle = '#eef2f7'; ctx.fillRect(0, 0, W, H);
      var circle = i % 2 === 0;
      var cx = W * (0.35 + 0.3 * ((i * 7) % 10) / 10);
      var cy = H * (0.35 + 0.3 * ((i * 5) % 10) / 10);
      var r = 70 + (i % 3) * 15;
      ctx.fillStyle = PALETTE[i % PALETTE.length];
      ctx.beginPath();
      if (circle) ctx.arc(cx, cy, r, 0, Math.PI * 2);
      else ctx.rect(cx - r, cy - r, r * 2, r * 2);
      ctx.fill();
      var poly = [];
      if (circle) {
        for (var k = 0; k < 24; k++) {
          var a = Math.PI * 2 * k / 24;
          poly.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
        }
      } else {
        poly = [[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]];
      }
      addInstances(canvas, W, H, [{ points: poly, label: circle ? '圆形' : '方块' }], 'demo' + i);
    }
    state.demo = true;
  }

  function pointInPoly(x, y, poly) {
    var inside = false;
    for (var i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      var xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
      if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi)) inside = !inside;
    }
    return inside;
  }

  function samplePoint(inst) {
    var bb = inst.box;
    for (var t = 0; t < 30; t++) {
      var x = bb[0] + Math.random() * (bb[2] - bb[0]);
      var y = bb[1] + Math.random() * (bb[3] - bb[1]);
      if (pointInPoly(x, y, inst.polygon)) return { x: x, y: y };
    }
    return { x: (bb[0] + bb[2]) / 2, y: (bb[1] + bb[3]) / 2 };
  }

  function sampleNegative(inst) {
    for (var t = 0; t < 50; t++) {
      var x = Math.random() * inst.width, y = Math.random() * inst.height;
      if (!pointInPoly(x, y, inst.polygon)) return { x: x, y: y };
    }
    return { x: 2, y: 2 };
  }

  // ---------------- 特征与目标掩码 ----------------
  async function sourceBitmap(source, width, height) {
    if (source && source.getContext) return { canvas: source, width: width, height: height, close: false };
    var bmp = await DataLoader.loadBitmap(source);
    return { canvas: bmp, width: bmp.width, height: bmp.height, close: true };
  }

  function toPixels(source, w, h, inputW, inputH) {
    var off = document.createElement('canvas');
    off.width = inputW; off.height = inputH;
    var ctx = off.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(source, 0, 0, inputW, inputH);
    var d = ctx.getImageData(0, 0, inputW, inputH).data;
    var rgb = new Uint8Array(inputW * inputH * 3);
    for (var i = 0, p = 0; i < d.length; i += 4, p += 3) {
      rgb[p] = d[i]; rgb[p + 1] = d[i + 1]; rgb[p + 2] = d[i + 2];
    }
    return rgb;
  }

  function targetMask(inst, inputW, inputH) {
    var canvas = document.createElement('canvas');
    canvas.width = canvas.height = LOW;
    var ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, LOW, LOW);
    var sx = (LOW / MASK_SIZE) * (inputW / inst.width);
    var sy = (LOW / MASK_SIZE) * (inputH / inst.height);
    ctx.setTransform(sx, 0, 0, sy, 0, 0);
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    inst.polygon.forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
    ctx.closePath(); ctx.fill();
    var d = ctx.getImageData(0, 0, LOW, LOW).data;
    var out = new Float32Array(LOW * LOW);
    for (var i = 0, p = 0; i < out.length; i++, p += 4) out[i] = d[p] > 127 ? 1 : 0;
    return out;
  }

  async function waitStore() {
    for (var i = 0; i < 300; i++) {
      if (NanoSAMApp && NanoSAMApp.state && NanoSAMApp.state.store) return NanoSAMApp.state.store;
      await sleep(200);
    }
    throw new Error('NanoSAM 权重尚未加载完成');
  }

  async function prepareFeatures() {
    var store = await waitStore();
    state.store = store;
    if (state.cache) state.cache.forEach(function (c) { try { c.tensor.dispose(); } catch (e) {} });
    state.cache = new Map();
    var byImage = new Map();
    state.instances.forEach(function (inst) {
      if (!byImage.has(inst.imageKey)) byImage.set(inst.imageKey, inst);
    });
    var list = Array.from(byImage.values());
    var done = 0;
    for (var i = 0; i < list.length; i++) {
      var inst = list[i];
      status('编码图像 ' + (i + 1) + '/' + list.length + '（首次较慢）…');
      progress(i / list.length, '编码图像 ' + (i + 1) + '/' + list.length);
      var src = await sourceBitmap(inst.source, inst.width, inst.height);
      var inputSize = NanoSAM.Sam.getPreprocessShape(src.height, src.width);
      var rgb = toPixels(src.canvas, src.width, src.height, inputSize[1], inputSize[0]);
      var feat = NanoSAM.Sam.encode(store, rgb, inputSize[0], inputSize[1]);
      var data = await feat.data();
      feat.dispose();
      var tensor = tf.keep(tf.tensor4d(data, [1, 64, 64, 256]));
      state.cache.set(inst.imageKey, {
        tensor: tensor, width: inst.width, height: inst.height,
        inputSize: inputSize, inputW: inputSize[1], inputH: inputSize[0],
      });
      if (src.close) src.canvas.close();
      await yieldFrame();
      done++;
    }
    state.instances.forEach(function (inst) {
      var c = state.cache.get(inst.imageKey);
      inst.inputW = c.inputW; inst.inputH = c.inputH;
      inst.target = targetMask(inst, c.inputW, c.inputH);
      inst.feature = c.tensor;
    });
    // 按图像划分，避免同一图片泄漏到验证集
    var keys = Array.from(state.cache.keys());
    keys.sort();
    var valKeys = keys.filter(function (k, i) { return keys.length > 1 && i % 5 === 0; });
    state.train = state.instances.filter(function (x) { return valKeys.indexOf(x.imageKey) < 0; });
    state.val = state.instances.filter(function (x) { return valKeys.indexOf(x.imageKey) >= 0; });
    if (!state.val.length) state.val = state.train.slice(0, 1);
    progress(1, '数据就绪');
    status('数据就绪：' + state.instances.length + ' 个实例 / ' + keys.length + ' 张图', true);
    if ($('train-data-info')) {
      $('train-data-info').textContent = '实例 ' + state.instances.length + ' · 训练 ' + state.train.length +
        ' · 验证 ' + state.val.length + ' · 类别 ' + state.classes.join('、');
    }
    if ($('train-start')) $('train-start').disabled = false;
  }

  // ---------------- 可训练权重 ----------------
  function TrainableStore(base) {
    this.base = base;
    this.params = new Map();
    var manifest = base.manifest;
    manifest.tensors.forEach(function (spec) {
      var n = spec.name;
      var trainable = n.indexOf('mask_decoder.') === 0 ||
        (n.indexOf('prompt_encoder.') === 0 && n.indexOf('prompt_encoder.pe_layer.') !== 0);
      if (!trainable) return;
      var v = tf.tidy(function () { return tf.variable(base.get(n).clone(), true, n.replace(/[^A-Za-z0-9_]/g, '_')); });
      this.params.set(n, v);
    }, this);
  }
  TrainableStore.prototype.get = function (name) {
    return this.params.get(name) || this.base.get(name);
  };
  TrainableStore.prototype.has = function (name) {
    return this.params.has(name) || this.base.has(name);
  };
  TrainableStore.prototype.linear = function (name) {
    var v = this.params.get(name);
    return v ? v.transpose() : this.base.linear(name);
  };
  TrainableStore.prototype.conv = function (name) {
    var v = this.params.get(name);
    return v ? v.transpose([2, 3, 1, 0]) : this.base.conv(name);
  };
  TrainableStore.prototype.dispose = function () {
    this.params.forEach(function (v) { try { v.dispose(); } catch (e) {} });
    this.params.clear();
  };

  function promptTensors(inst, mode) {
    var points = [], labels = [];
    var wantBox = mode === 'box' || mode === 'both';
    var wantPoint = mode === 'point' || mode === 'both';
    if (wantPoint) {
      var p = samplePoint(inst);
      points.push([p.x * inst.inputW / inst.width, p.y * inst.inputH / inst.height]);
      labels.push(1);
      for (var i = 0; i < 2; i++) {
        var n = sampleNegative(inst);
        points.push([n.x * inst.inputW / inst.width, n.y * inst.inputH / inst.height]);
        labels.push(0);
      }
    }
    var box = null;
    if (wantBox) {
      box = [
        inst.box[0] * inst.inputW / inst.width,
        inst.box[1] * inst.inputH / inst.height,
        inst.box[2] * inst.inputW / inst.width,
        inst.box[3] * inst.inputH / inst.height,
      ];
    }
    var res = {};
    if (points.length) {
      res.points = {
        coords: tf.tensor3d([].concat.apply([], points), [1, points.length, 2], 'float32'),
        labels: tf.tensor2d(labels, [1, labels.length], 'float32'),
      };
    }
    if (box) res.boxes = tf.tensor2d(box, [1, 4], 'float32');
    return res;
  }

  function sampleLoss(inst, mode) {
    return tf.tidy(function () {
      var prompts = promptTensors(inst, mode);
      var pe = NanoSAM.PromptEncoder.densePE(state.trainStore, 64, 64);
      var enc = NanoSAM.PromptEncoder.encodePrompts(state.trainStore, prompts);
      var out = NanoSAM.MaskDecoder.predictMasks(inst.feature, pe, enc.sparse, enc.dense, false, state.trainStore);
      var logits = out.masks.reshape([LOW * LOW]);
      var target = tf.tensor1d(inst.target);
      var bce = tf.maximum(logits, 0).sub(logits.mul(target))
        .add(tf.log(tf.exp(tf.neg(tf.abs(logits))).add(1)));
      var prob = tf.sigmoid(logits);
      var inter = tf.sum(prob.mul(target));
      var dice = tf.sub(1, inter.mul(2).add(1).div(tf.sum(prob).add(tf.sum(target)).add(1)));
      return tf.mean(bce).add(dice);
    });
  }

  function predictMask(inst, mode) {
    return tf.tidy(function () {
      var prompts = promptTensors(inst, mode || 'both');
      var pe = NanoSAM.PromptEncoder.densePE(state.trainStore, 64, 64);
      var enc = NanoSAM.PromptEncoder.encodePrompts(state.trainStore, prompts);
      var out = NanoSAM.MaskDecoder.predictMasks(inst.feature, pe, enc.sparse, enc.dense, false, state.trainStore);
      return out.masks.reshape([LOW * LOW]);
    });
  }

  function binaryMetrics(logits, target) {
    var p = tf.sigmoid(logits).dataSync();
    var inter = 0, pa = 0, pb = 0;
    for (var i = 0; i < p.length; i++) {
      var a = p[i] > 0.5 ? 1 : 0, b = target[i] > 0.5 ? 1 : 0;
      if (a && b) inter++;
      pa += a; pb += b;
    }
    var union = pa + pb - inter;
    return { iou: union ? inter / union : 1, dice: (pa + pb) ? 2 * inter / (pa + pb) : 1 };
  }

  async function evaluate() {
    var iou = 0, dice = 0, n = 0;
    for (var i = 0; i < state.val.length; i++) {
      var logits = predictMask(state.val[i], 'both');
      var m = binaryMetrics(logits, state.val[i].target);
      logits.dispose();
      iou += m.iou; dice += m.dice; n++;
    }
    return { iou: iou / Math.max(1, n), dice: dice / Math.max(1, n) };
  }

  // ---------------- 训练 ----------------
  function isGpuLoss(e) {
    var msg = String((e && (e.message || e.reason)) || e || '');
    return tf.getBackend() === 'webgpu' &&
      /webgpu|mapAsync|GPUBuffer|Instance|device\s*(lost|removed|destroyed)/i.test(msg);
  }

  function clearFeatures() {
    if (state.cache) {
      state.cache.forEach(function (c) { try { c.tensor.dispose(); } catch (e) {} });
      state.cache = new Map();
    }
    state.instances.forEach(function (inst) { inst.feature = null; });
  }

  async function switchBackendForGpuLoss(proactive) {
    if (state.trainStore) { try { state.trainStore.dispose(); } catch (e) {} state.trainStore = null; }
    state.optimizer = null;
    clearFeatures();
    var candidates = tf.getBackend() === 'webgpu' ? ['webgl', 'cpu'] : ['cpu'];
    var switched = '';
    for (var i = 0; i < candidates.length; i++) {
      try {
        await tf.setBackend(candidates[i]);
        await tf.ready();
        if (tf.getBackend() === candidates[i]) { switched = candidates[i]; break; }
      } catch (e) { /* 尝试下一个后端 */ }
    }
    if (!switched) throw new Error('WebGPU 设备丢失，且 WebGL/CPU 后端均不可用');
    // 旧后端的权重张量已失效，重新加载
    var store = await NanoSAM.loadWeightsFromUrl('../models/nanosam', 'manifest.json', 'weights.bin');
    state.store = store;
    if (window.NanoSAMApp && NanoSAMApp.state) {
      NanoSAMApp.state.store = store;
      NanoSAMApp.state.features = null;
      NanoSAMApp.state.ready = false;
      NanoSAMApp.state.error = '';
    }
    log(proactive
      ? '训练阶段已切换到 ' + switched + ' 后端（WebGPU 长时间训练易触发设备丢失）'
      : 'WebGPU 设备丢失，已切换到 ' + switched + '，重新编码图像后继续训练', proactive ? 'ok' : 'bad');
  }

  async function trainOnce() {
    if (!state.cache.size) await prepareFeatures();
    state.trainStore = new TrainableStore(state.store);
    state.optimizer = tf.train.adam(state.lr);
    log('开始微调：' + state.train.length + ' 个训练实例，' + state.epochs + ' epoch，lr ' + state.lr, 'ok');
    status('训练中…');
    for (var epoch = 1; epoch <= state.epochs && !state.stop; epoch++) {
      var order = state.train.slice().sort(function () { return Math.random() - 0.5; });
      var sum = 0;
      for (var i = 0; i < order.length; i++) {
        while (state.paused && !state.stop) await sleep(200);
        if (state.stop) break;
        var inst = order[i];
        var modes = ['box', 'point', 'both'];
        var mode = modes[(i + epoch) % 3];
        var cost = state.optimizer.minimize(function () { return sampleLoss(inst, mode); }, true);
        var v = (await cost.data())[0];
        cost.dispose();
        if (!Number.isFinite(v)) throw new Error('损失出现 NaN，请降低学习率后重试');
        sum += v; state.step++; state.loss = v;
        progress((epoch - 1 + (i + 1) / order.length) / state.epochs,
          'epoch ' + epoch + '/' + state.epochs + ' · step ' + state.step + ' · loss ' + v.toFixed(4));
        if ($('train-metrics')) $('train-metrics').textContent = 'loss ' + v.toFixed(4) + ' · 已训练 ' + state.step + ' 步';
        await yieldFrame();
      }
      var m = await evaluate();
      log('epoch ' + epoch + '/' + state.epochs + ' · loss ' + (sum / Math.max(1, order.length)).toFixed(4) +
        ' · val IoU ' + m.iou.toFixed(3) + ' · Dice ' + m.dice.toFixed(3));
      if ($('train-val')) $('train-val').textContent = 'IoU ' + m.iou.toFixed(3) + ' · Dice ' + m.dice.toFixed(3);
    }
    commitWeights();
  }

  async function start() {
    if (state.running) return;
    if (!state.instances.length) { log('请先加载训练数据', 'bad'); return; }
    try {
      state.running = true; state.stop = false; state.paused = false;
      state.epochs = Math.max(1, +$('train-epochs').value || 2);
      state.lr = +$('train-lr').value || 0.0001;
      if (tf.getBackend() === 'webgpu') await switchBackendForGpuLoss(true);
      var retried = false;
      while (true) {
        try {
          await trainOnce();
          break;
        } catch (e) {
          if (!retried && isGpuLoss(e)) {
            retried = true;
            status('WebGPU 设备丢失，切换后端重试…');
            await switchBackendForGpuLoss();
            state.stop = false; state.paused = false; state.step = 0;
            progress(0, '切换后端后重新训练');
            continue;
          }
          throw e;
        }
      }
      progress(1, state.stop ? '已停止' : '训练完成');
      status(state.stop ? '训练已停止' : '训练完成，推理将使用微调后的解码器', true);
      log(state.stop ? '训练已停止，已应用当前权重' : '训练完成，已应用微调权重；可导出或直接推理', 'ok');
      if ($('train-export')) $('train-export').disabled = false;
      notify('nanosam-trained', { steps: state.step, loss: state.loss });
    } catch (e) {
      console.error(e);
      log('训练失败：' + e.message, 'bad');
      status('训练失败：' + e.message, false);
      notify('nanosam-error', { message: e.message });
    } finally {
      state.running = false;
    }
  }

  function commitWeights() {
    if (!state.trainStore) return;
    var base = state.store;
    state.trainStore.params.forEach(function (v, name) {
      var old = base.tensors.get(name);
      if (old) old.dispose();
      base.tensors.set(name, tf.keep(v.clone()));
    });
    base.cache.forEach(function (t) { try { t.dispose(); } catch (e) {} });
    base.cache.clear();
    state.trainStore.dispose();
    state.trainStore = null;
  }

  // ---------------- 导出 ----------------
  function download(name, blob) {
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }

  async function exportWeights() {
    try {
      if (!state.store) throw new Error('权重未加载');
      var manifest = JSON.parse(JSON.stringify(state.store.manifest));
      var total = 0;
      manifest.tensors.forEach(function (t) { total += t.bytes / 4; });
      var buf = new Float32Array(total), off = 0;
      for (var i = 0; i < manifest.tensors.length; i++) {
        var spec = manifest.tensors[i];
        var d = state.store.get(spec.name).dataSync();
        buf.set(d, off);
        off += d.length;
      }
      download('nanosam-manifest.json', new Blob([JSON.stringify(manifest, null, 2)], { type: 'application/json' }));
      download('nanosam-weights.bin', new Blob([buf.buffer], { type: 'application/octet-stream' }));
      log('已导出微调权重（' + (total * 4 / 1048576).toFixed(1) + ' MB），可替换 models/nanosam 或在页面导入', 'ok');
    } catch (e) {
      log('导出失败：' + e.message, 'bad');
    }
  }

  // ---------------- 绑定 ----------------
  async function loadLocal(input) {
    try {
      if (!input.files || !input.files.length) return;
      resetData();
      status('解析本地标注…');
      await collectLocal(input.files);
      await prepareFeatures();
      log('本地数据就绪：' + state.instances.length + ' 个实例', 'ok');
    } catch (e) {
      log('数据加载失败：' + e.message, 'bad');
      status('数据加载失败', false);
    }
  }

  async function loadServerDataset() {
    try {
      var id = $('train-dataset').value;
      if (!id) return;
      var list = await DatasetSource.listDatasets();
      var ds = list.filter(function (d) { return String(d.id) === String(id); })[0];
      if (!ds) throw new Error('数据集不存在');
      resetData();
      status('下载数据集…');
      await collectDataset(ds);
      await prepareFeatures();
      log('数据集「' + ds.name + '」就绪：' + state.instances.length + ' 个实例', 'ok');
    } catch (e) {
      log('数据集加载失败：' + e.message, 'bad');
      status('数据加载失败', false);
    }
  }

  function resetData() {
    state.instances = []; state.train = []; state.val = []; state.classes = [];
    state.cache.forEach(function (c) { try { c.tensor.dispose(); } catch (e) {} });
    state.cache.clear();
    state.demo = false;
    if ($('train-start')) $('train-start').disabled = true;
    if ($('train-export')) $('train-export').disabled = true;
    if ($('train-data-info')) $('train-data-info').textContent = '尚未加载数据';
    if ($('train-val')) $('train-val').textContent = '-';
    if ($('train-metrics')) $('train-metrics').textContent = '-';
  }

  async function useDemo() {
    try {
      resetData();
      demoData();
      await prepareFeatures();
      log('已生成 6 张合成图 / 6 个分割实例（无需文件）', 'ok');
    } catch (e) {
      log('演示数据失败：' + e.message, 'bad');
      status('演示数据失败', false);
    }
  }

  async function initPicker() {
    if (typeof DatasetSource === 'undefined') return;
    try {
      var list = await DatasetSource.listDatasets();
      if (!list.length) return;
      var sel = $('train-dataset');
      sel.innerHTML = '<option value="">选择数据集…</option>' + list.map(function (d) {
        return '<option value="' + d.id + '">' + (d.name || d.id) + '（' + (d.imageCount || 0) + '）</option>';
      }).join('');
      $('train-dataset-row').style.display = '';
    } catch (e) {}
  }

  function bind() {
    if (!$('train-start')) return;
    $('train-start').addEventListener('click', start);
    $('train-pause').addEventListener('click', function () {
      state.paused = !state.paused;
      this.textContent = state.paused ? '继续' : '暂停';
    });
    $('train-stop').addEventListener('click', function () { state.stop = true; });
    $('train-folder').addEventListener('change', function () { loadLocal(this); });
    $('train-demo').addEventListener('click', useDemo);
    $('train-export').addEventListener('click', exportWeights);
    if ($('train-dataset-btn')) $('train-dataset-btn').addEventListener('click', loadServerDataset);
    initPicker();
    log('训练面板就绪：加载分割数据或点击「演示数据」开始。');
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind);
  else bind();

  window.NanoSAMTrain = {
    state: state, start: start, prepareFeatures: prepareFeatures,
    exportWeights: exportWeights, useDemo: useDemo,
  };
})();
