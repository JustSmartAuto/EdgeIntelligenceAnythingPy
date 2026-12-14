/* YOLO26 训练 / 推理工作台（分类、定位、语义分割） */
(function () {
  'use strict';

  var TASK_CFG = {
    classify: { config: 'configs/yolo26-cls.yaml', title: '图像分类', size: 128 },
    locate: { config: 'configs/yolo26.yaml', title: '目标定位', size: 128 },
    segment: { config: 'configs/yolo26-sem.yaml', title: '图像分割', size: 128 },
  };
  var PALETTE = ['#000000', '#ef4444', '#f59e0b', '#10b981', '#3b82f6', '#a855f7', '#ec4899', '#14b8a6', '#eab308', '#6366f1'];
  var IMAGE_RE = /\.(jpe?g|png|webp|bmp)$/i;

  var computeInitPromise = null;

  var state = {
    task: 'classify', model: null, classes: [], samples: [], train: [], val: [],
    size: 128, nc: 0, running: false, paused: false, stop: false,
    history: [], configText: '', manifest: null, inferenceImage: null,
    inferenceBitmap: null, stats: null,
  };

  function $(id) { return document.getElementById(id); }
  function log(msg, cls) {
    var el = $('log');
    if (!el) return;
    var line = document.createElement('div');
    if (cls) line.className = cls;
    line.textContent = msg;
    el.appendChild(line);
    el.scrollTop = el.scrollHeight;
  }
  function status(text) { if ($('status')) $('status').textContent = text; }
  function setProgress(v, label) {
    if ($('progressBar')) $('progressBar').style.width = Math.max(0, Math.min(100, v * 100)).toFixed(1) + '%';
    if ($('progressText') && label) $('progressText').textContent = label;
  }
  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  // 后台标签页中 requestAnimationFrame 可能暂停，用定时器兜底避免训练卡死
  function yieldFrame() {
    return new Promise(function (resolve) {
      var done = false;
      var timer = setTimeout(function () { if (!done) { done = true; resolve(); } }, 40);
      tf.nextFrame().then(function () {
        if (!done) { done = true; clearTimeout(timer); resolve(); }
      });
    });
  }
  function baseName(path) { return String(path || '').replace(/\\/g, '/').split('/').pop(); }
  function withoutExt(name) { return String(name).replace(/\.[^.]+$/, ''); }
  function imageFiles(list) { return Array.from(list || []).filter(function (f) { return IMAGE_RE.test(f.name); }); }

  // ---------------- 任务与配置 ----------------
  function initTask() {
    var q = new URLSearchParams(location.search);
    var task = q.get('task') || 'classify';
    if (!TASK_CFG[task]) task = 'classify';
    state.task = task;
    state.size = TASK_CFG[task].size;
    document.body.setAttribute('data-task', task);
    if ($('taskLabel')) $('taskLabel').textContent = TASK_CFG[task].title;
    if (q.get('embed') === '1') document.body.classList.add('embed');
    var sel = $('size');
    if (sel) sel.value = String(state.size);
    Array.prototype.forEach.call(document.querySelectorAll('[data-task-link]'), function (a) {
      a.classList.toggle('active', a.getAttribute('data-task-link') === task);
    });
  }

  async function loadConfigText() {
    if (state.configText) return state.configText;
    var resp = await fetch(TASK_CFG[state.task].config, { cache: 'no-store' });
    if (!resp.ok) throw new Error('读取模型配置失败：' + resp.status + '（请通过 HTTP 打开本页）');
    state.configText = await resp.text();
    return state.configText;
  }

  function classNamesForTask(labels) {
    // 语义分割包含背景类 0
    return state.task === 'segment' ? ['背景'].concat(labels) : labels.slice();
  }

  function buildModel() {
    var nc = state.classes.length;
    if (!nc) throw new Error('请先加载数据集或模型');
    state.nc = nc;
    var scale = ($('scale') && $('scale').value) || 'n';
    var model = YOLO26.buildFromYamlText(state.configText, { scale: scale, nc: nc });
    if (state.task === 'locate' && model.detect) model.detect.trainSingle = true;
    model.setTraining(true);
    state.model = model;
    state.stats = { params: model.numParams(), scale: scale, nc: nc };
    if ($('modelInfo')) {
      $('modelInfo').textContent = 'YOLO26' + scale + ' · ' + model.numParams().toLocaleString() + ' 参数 · ' + nc + ' 类 · 输入 ' + state.size + '×' + state.size;
    }
    return model;
  }

  // ---------------- 数据集 ----------------
  function shapeToBoxPoints(s) {
    if (s.box) {
      var b = s.box;
      if (Array.isArray(b)) return [b[0], b[1], b[2], b[3]];
      return [b.x, b.y, b.x + b.w, b.y + b.h];
    }
    var pts = s.points || [];
    if (String(s.shapeType || '').toLowerCase() === 'circle' && pts.length && !Array.isArray(pts[0])) {
      return [pts[0] - pts[2], pts[1] - pts[2], pts[0] + pts[2], pts[1] + pts[2]];
    }
    var xs = [], ys = [];
    pts.forEach(function (p) { if (Array.isArray(p)) { xs.push(+p[0]); ys.push(+p[1]); } });
    if (xs.length < 2) return null;
    return [Math.min.apply(null, xs), Math.min.apply(null, ys), Math.max.apply(null, xs), Math.max.apply(null, ys)];
  }

  async function localAnnotations(files) {
    var images = imageFiles(files);
    var jsonByBase = {};
    Array.from(files).filter(function (f) { return /\.json$/i.test(f.name); }).forEach(function (f) {
      jsonByBase[withoutExt(baseName(f.name))] = f;
    });
    var out = [];
    for (var i = 0; i < images.length; i++) {
      var img = images[i];
      var jf = jsonByBase[withoutExt(baseName(img.name))] || jsonByBase[withoutExt(baseName(img.webkitRelativePath || img.name))];
      if (!jf) continue;
      var obj;
      try { obj = JSON.parse(await jf.text()); } catch (e) { continue; }
      var width = +(obj.imageWidth || obj.width || 0), height = +(obj.imageHeight || obj.height || 0);
      if (!width || !height) {
        try {
          var bmp = await DataLoader.loadBitmap(img);
          width = bmp.width; height = bmp.height;
          if (bmp.close) bmp.close();
        } catch (e) { continue; }
      }
      out.push({ file: img.name, name: img.name, width: width, height: height, shapes: obj.shapes || [] });
    }
    return out;
  }

  function rasterizeClasses(ann, labels, size) {
    var canvas = document.createElement('canvas');
    canvas.width = canvas.height = size;
    var ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, size, size);
    (ann.shapes || []).forEach(function (s) {
      var ci = labels.indexOf(s.label) + 1;
      if (ci <= 0) return;
      var pts = s.points || [];
      var isPoly = Array.isArray(pts) && pts.length >= 3 && Array.isArray(pts[0]);
      var box = shapeToBoxPoints(s);
      if (!isPoly && !box) return;
      ctx.fillStyle = 'rgb(' + ci + ',0,0)';
      ctx.beginPath();
      if (isPoly) {
        pts.forEach(function (p, i) {
          var x = +p[0] * size / ann.width, y = +p[1] * size / ann.height;
          if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        });
      } else {
        ctx.rect(box[0] * size / ann.width, box[1] * size / ann.height,
          (box[2] - box[0]) * size / ann.width, (box[3] - box[1]) * size / ann.height);
      }
      ctx.closePath(); ctx.fill();
    });
    var d = ctx.getImageData(0, 0, size, size).data;
    var mask = new Uint8Array(size * size), fg = 0;
    for (var i = 0; i < mask.length; i++) { mask[i] = d[i * 4]; if (mask[i]) fg++; }
    return { mask: mask, fgRatio: fg / mask.length };
  }

  function buildSegmentSamples(files, annotations, size) {
    var labels = [];
    annotations.forEach(function (a) {
      (a.shapes || []).forEach(function (s) {
        if (s.label && labels.indexOf(s.label) < 0) labels.push(s.label);
      });
    });
    labels.sort();
    var byName = {};
    imageFiles(files).forEach(function (f) { byName[baseName(f.name)] = f; });
    var samples = [], skipped = 0;
    annotations.forEach(function (a) {
      var img = byName[baseName(a.file || a.name)] || byName[baseName(a.name)];
      if (!img) { skipped++; return; }
      var info = rasterizeClasses(a, labels, size);
      if (info.fgRatio < 0.0001) { skipped++; return; }
      samples.push({
        file: img, name: baseName(img.name), width: a.width, height: a.height,
        mask: info.mask, splitKey: 'local:' + baseName(img.name), fgRatio: info.fgRatio,
      });
    });
    return { classes: labels, samples: samples, skipped: skipped, usable: labels.length > 0 && samples.length >= 4 };
  }

  async function decodeAll(samples, size, image) {
    for (var i = 0; i < samples.length; i++) {
      var bmp = await DataLoader.loadBitmap(samples[i].file);
      samples[i].data = DataLoader.toUint8(bmp, size);
      if (bmp.close) bmp.close();
      if (i % 8 === 0) await yieldFrame();
    }
    return samples;
  }

  async function prepare(files, annotations) {
    setProgress(0, '解析数据…');
    state.classes = [];
    state.train = []; state.val = []; state.samples = [];
    if (state.task === 'classify') {
      var cl = DataLoader.buildClassifySamples(files);
      if (!cl.usable) throw new Error('分类需要至少 2 个类别、4 张图片（按类别子目录组织）');
      state.classes = cl.classes;
      state.samples = cl.samples;
      await decodeAll(state.samples, state.size);
    } else if (state.task === 'locate') {
      var det = DataLoader.buildDetectSamples(files, annotations);
      if (!det.usable) throw new Error('定位需要至少 1 个类别、4 张带标注图片');
      state.classes = det.classes;
      state.samples = det.samples;
      await decodeAll(state.samples, state.size);
    } else {
      var seg = buildSegmentSamples(files, annotations, state.size);
      if (!seg.usable) throw new Error('分割需要至少 1 个类别、4 张带多边形/框标注的图片');
      state.classes = seg.classes;
      state.samples = seg.samples;
      await decodeAll(state.samples, state.size);
    }
    var split = DataLoader.splitSamples(state.samples, { mode: 'auto', task: state.task, testRatio: 0.2, seed: 20261213 });
    state.train = split.train;
    state.val = split.val;
    if (!state.train.length) throw new Error('训练集为空');
    if (!state.val.length) state.val = state.train.slice(0, 1);
    state.classes = classNamesForTask(state.classes);
    state.decodedSize = state.size;
    setProgress(0, '数据就绪');
    renderDataset();
    return state;
  }

  function renderDataset() {
    var parts = ['样本 ' + state.samples.length, '训练 ' + state.train.length, '验证 ' + state.val.length, '类别 ' + state.classes.length];
    if ($('datasetInfo')) $('datasetInfo').textContent = parts.join(' · ');
    if ($('classList')) $('classList').textContent = state.classes.join('、');
    if ($('startBtn')) $('startBtn').disabled = false;
    if ($('inferBtn')) $('inferBtn').disabled = false;
  }

  async function loadLocal(input) {
    try {
      status('解析本地数据…');
      var files = Array.from(input.files || []);
      if (!files.length) return;
      var annotations = state.task === 'classify' ? [] : (await localAnnotations(files));
      await prepare(files, annotations);
      log('数据集就绪：' + state.samples.length + ' 个样本，' + state.classes.length + ' 个类别', 'ok');
      status('数据就绪');
    } catch (e) {
      log('数据加载失败：' + e.message, 'bad');
      status('数据加载失败');
    }
  }

  async function loadDatasetFromServer() {
    try {
      var id = $('datasetSelect').value;
      if (!id) return;
      var list = await DatasetSource.listDatasets();
      var ds = list.filter(function (d) { return String(d.id) === String(id); })[0];
      if (!ds) throw new Error('数据集不存在');
      status('下载数据集…');
      var loaded = await DatasetSource.load(ds, state.task, function (done, total, phase) {
        setProgress(done / Math.max(1, total), phase + ' ' + done + '/' + total);
      });
      await prepare(loaded.files, loaded.annotations);
      log('数据集「' + ds.name + '」就绪，跳过 ' + loaded.skipped + ' 条', 'ok');
      status('数据就绪');
    } catch (e) {
      log('数据集加载失败：' + e.message, 'bad');
      status('数据加载失败');
    }
  }

  async function initDatasetPicker() {
    if (typeof DatasetSource === 'undefined') return;
    try {
      var list = await DatasetSource.listDatasets();
      if (!list.length) return;
      var sel = $('datasetSelect');
      sel.innerHTML = '<option value="">选择数据集…</option>' + list.map(function (d) {
        return '<option value="' + d.id + '">' + (d.name || d.id) + '（' + (d.imageCount || 0) + '）</option>';
      }).join('');
      $('datasetRow').style.display = '';
    } catch (e) { /* file:// 或未启动服务时隐藏 */ }
  }

  // ---------------- 训练 ----------------
  function makeX(items, flip, augment) {
    var tensors = items.map(function (s) {
      return tf.tensor3d(s.data, [state.size, state.size, 3], 'float32').div(255);
    });
    var x = tf.stack(tensors);
    tensors.forEach(function (t) { t.dispose(); });
    if (flip) { var f = tf.image.flipLeftRight(x); x.dispose(); x = f; }
    if (augment) {
      var b = 0.9 + Math.random() * 0.2;
      var y = x.mul(b).clipByValue(0, 1); x.dispose(); x = y;
    }
    return x;
  }

  function makeMasks(items, flip) {
    var n = state.size * state.size;
    var flat = new Uint8Array(items.length * n);
    items.forEach(function (s, i) { flat.set(s.mask, i * n); });
    var t = tf.tensor4d(flat, [items.length, state.size, state.size, 1], 'int32');
    if (flip) { var f = tf.image.flipLeftRight(t.toFloat()); t.dispose(); t = f.toInt(); }
    return t;
  }

  function detectTargets(items, flip) {
    return items.map(function (s) {
      return (s.boxes || []).map(function (b) {
        return {
          x: (flip ? 1 - b.x - b.w : b.x) * state.size,
          y: b.y * state.size,
          w: b.w * state.size,
          h: b.h * state.size,
          classId: b.classId,
        };
      });
    });
  }

  function weightDecayTerm() {
    var params = state.model.params();
    var sum = tf.scalar(0);
    params.forEach(function (p) {
      var q = p.square().sum();
      var next = sum.add(q);
      sum.dispose(); q.dispose(); sum = next;
    });
    return sum;
  }

  function computeLoss(x, items, flip, augment) {
    var wd = +(($('weightDecay') && $('weightDecay').value) || 0.0001);
    return tf.tidy(function () {
      var out = state.model.forward(x);
      var loss;
      if (state.task === 'classify') {
        var labels = tf.tensor1d(items.map(function (s) { return s.labelIndex; }), 'int32');
        loss = YOLO26.loss.classificationLoss(out, labels, state.nc, 0.1);
      } else if (state.task === 'locate') {
        var r = YOLO26.loss.detectionLoss(state.model.detect, out.one2one.feats, out.one2one, detectTargets(items, flip), state.nc);
        loss = r.loss;
      } else {
        var masks = makeMasks(items, flip);
        loss = YOLO26.loss.segmentationLoss(out, masks, state.size);
      }
      var l2 = weightDecayTerm().mul(wd);
      return loss.add(l2);
    });
  }

  async function evaluate() {
    state.model.setTraining(false);
    if (state.task === 'classify') {
      var correct = 0, total = 0, conf = {};
      for (var i = 0; i < state.val.length; i += 8) {
        var items = state.val.slice(i, i + 8);
        var x = makeX(items, false, false);
        var logits = state.model.forward(x);
        var prob = tf.softmax(logits);
        var pred = prob.argMax(-1).dataSync();
        items.forEach(function (s, j) {
          total++;
          if (pred[j] === s.labelIndex) correct++;
          conf[s.labelIndex] = conf[s.labelIndex] || { tp: 0, fp: 0, fn: 0 };
          if (pred[j] === s.labelIndex) conf[s.labelIndex].tp++;
          else { conf[s.labelIndex].fn++; conf[pred[j]] = conf[pred[j]] || { tp: 0, fp: 0, fn: 0 }; conf[pred[j]].fp++; }
        });
        logits.dispose(); prob.dispose(); x.dispose();
      }
      var f1 = 0, keys = Object.keys(conf);
      keys.forEach(function (k) { var c = conf[k]; f1 += 2 * c.tp / Math.max(1, 2 * c.tp + c.fp + c.fn); });
      return { acc: correct / Math.max(1, total), f1: f1 / Math.max(1, keys.length) };
    }
    if (state.task === 'locate') {
      var preds = [], gts = [];
      for (var j = 0; j < state.val.length; j += 4) {
        var bitems = state.val.slice(j, j + 4);
        var bx = makeX(bitems, false, false);
        var out = state.model.forward(bx);
        var dets = YOLO26.loss.decodeDetections(out, 0.25);
        preds = preds.concat(dets);
        gts = gts.concat(bitems.map(function (s) {
          return (s.boxes || []).map(function (b) {
            return { x: b.x * state.size, y: b.y * state.size, w: b.w * state.size, h: b.h * state.size, classId: b.classId };
          });
        }));
        out.dispose(); bx.dispose();
      }
      return { map50: YOLO26.loss.computeAP(preds, gts, state.nc, 0.5) };
    }
    var accSum = 0, miouSum = 0, batches = 0;
    for (var k = 0; k < state.val.length; k += 4) {
      var sitems = state.val.slice(k, k + 4);
      var sx = makeX(sitems, false, false);
      var logits2 = state.model.forward(sx);
      var h = logits2.shape[1], w = logits2.shape[2];
      var masks = makeMasks(sitems, false);
      var lab = tf.image.resizeNearestNeighbor(masks.toFloat(), [h, w]).squeeze(-1).toInt();
      var m = YOLO26.loss.segMetrics(logits2.argMax(-1), lab, state.nc);
      accSum += m.acc; miouSum += m.miou; batches++;
      logits2.dispose(); lab.dispose(); masks.dispose(); sx.dispose();
    }
    return { acc: accSum / Math.max(1, batches), miou: miouSum / Math.max(1, batches) };
  }

  async function train() {
    if (state.running) return;
    try {
      if (!state.train.length) throw new Error('请先加载训练数据');
      await loadConfigText();
      state.running = true; state.stop = false; state.paused = false;
      $('backend').disabled = true;
      $('computeDevice').disabled = true;
      await initBackend();
      var epochs = Math.max(1, +$('epochs').value || 5);
      var batchSize = Math.max(1, +$('batch').value || 4);
      var baseLr = +$('lr').value || 0.001;
      if (state.decodedSize && +$('size').value !== state.decodedSize) {
        $('size').value = String(state.decodedSize);
        log('训练输入尺寸已固定为数据加载时的 ' + state.decodedSize + '（修改尺寸需重新加载数据）', 'warn');
      }
      state.size = state.decodedSize || (+$('size').value || state.size);
      buildModel();
      state.history = [];
      var optimizer = tf.train.adam(baseLr);
      var stepsPerEpoch = Math.ceil(state.train.length / batchSize);
      log('开始训练 YOLO26' + state.stats.scale + '：' + epochs + ' epoch，' + state.train.length + ' 样本，batch ' + batchSize, 'ok');
      for (var epoch = 1; epoch <= epochs && !state.stop; epoch++) {
        var order = DataLoader.shuffle(state.train.slice(), 20261213 + epoch);
        var lr = baseLr * 0.5 * (1 + Math.cos(Math.PI * (epoch - 1) / epochs));
        optimizer.learningRate = lr;
        var sumLoss = 0, steps = 0;
        for (var i = 0; i < order.length; i += batchSize) {
          while (state.paused && !state.stop) await sleep(200);
          if (state.stop) break;
          var items = order.slice(i, i + batchSize);
          var flip = Math.random() < 0.5;
          var x = makeX(items, flip, true);
          var cost = optimizer.minimize(function () { return computeLoss(x, items, flip, true); }, true);
          var v = (await cost.data())[0];
          cost.dispose(); x.dispose();
          sumLoss += v; steps++;
          setProgress((epoch - 1 + (i + items.length) / order.length) / epochs,
            'epoch ' + epoch + '/' + epochs + ' · loss ' + (sumLoss / steps).toFixed(4));
          await yieldFrame();
        }
        var metrics = await evaluate();
        state.model.setTraining(true);
        var row = { epoch: epoch, loss: sumLoss / Math.max(1, steps), lr: lr, metrics: metrics };
        state.history.push(row);
        var msg = 'epoch ' + epoch + '/' + epochs + ' · loss ' + row.loss.toFixed(4) + ' · ' +
          (state.task === 'classify' ? 'acc ' + metrics.acc.toFixed(3) + ' F1 ' + metrics.f1.toFixed(3) :
            state.task === 'locate' ? 'mAP@0.5 ' + metrics.map50.toFixed(3) :
              'pixelAcc ' + metrics.acc.toFixed(3) + ' mIoU ' + metrics.miou.toFixed(3));
        log(msg);
        if ($('metrics')) $('metrics').textContent = msg;
        await yieldFrame();
      }
      setProgress(1, state.stop ? '已停止' : '训练完成');
      log(state.stop ? '训练已停止' : '训练完成，可保存模型或直接推理', 'ok');
      status(state.stop ? '已停止' : '训练完成');
      if (state.model) state.model.setTraining(false);
      window.parent && window.parent !== window && window.parent.postMessage({ type: 'yolo26-trained', task: state.task, params: state.stats && state.stats.params }, '*');
    } catch (e) {
      console.error(e);
      log('训练失败：' + e.message, 'bad');
      status('训练失败');
    } finally {
      state.running = false;
      $('backend').disabled = false;
      $('computeDevice').disabled = false;
    }
  }

  // ---------------- 推理 ----------------
  function drawBase(bitmap) {
    var canvas = $('canvas');
    var maxSide = 640;
    var scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    var ctx = canvas.getContext('2d');
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return canvas;
  }

  async function infer() {
    try {
      if (!state.model) {
        await loadConfigText();
        if (!state.classes.length) throw new Error('请先加载训练数据或模型');
        buildModel();
      }
      var input = $('imageInput');
      if (!input.files || !input.files[0]) throw new Error('请选择图片');
      status('推理中…');
      var bmp = await DataLoader.loadBitmap(input.files[0]);
      state.inferenceBitmap = bmp;
      var canvas = drawBase(bmp);
      var x = tf.tidy(function () {
        return tf.tensor3d(DataLoader.toUint8(bmp, state.size), [state.size, state.size, 3], 'float32').div(255).expandDims(0);
      });
      state.model.setTraining(false);
      var out = state.model.forward(x);
      x.dispose();
      if (state.task === 'classify') {
        var prob = tf.softmax(out).dataSync();
        out.dispose();
        var top = Array.prototype.map.call(prob, function (p, i) { return [p, i]; }).sort(function (a, b) { return b[0] - a[0]; }).slice(0, 5);
        $('result').innerHTML = top.map(function (t) {
          return '<div class="pred"><span>' + (state.classes[t[1]] || t[1]) + '</span><b>' + (t[0] * 100).toFixed(1) + '%</b></div>';
        }).join('');
        log('分类结果：' + (state.classes[top[0][1]] || top[0][1]) + ' ' + (top[0][0] * 100).toFixed(1) + '%');
      } else if (state.task === 'locate') {
        var dets = YOLO26.loss.decodeDetections(out, +(($('conf').value) || 0.25))[0];
        out.dispose();
        var ctx = canvas.getContext('2d');
        var sx = canvas.width / state.size, sy = canvas.height / state.size;
        dets.forEach(function (d) {
          var b = d.box;
          ctx.strokeStyle = PALETTE[(d.classId % (PALETTE.length - 1)) + 1];
          ctx.lineWidth = 2;
          ctx.strokeRect(b[0] * sx, b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
          ctx.fillStyle = ctx.strokeStyle;
          ctx.font = '12px sans-serif';
          ctx.fillText((state.classes[d.classId] || d.classId) + ' ' + d.score.toFixed(2), b[0] * sx + 2, Math.max(12, b[1] * sy - 4));
        });
        $('result').innerHTML = '<div class="pred"><span>检测数</span><b>' + dets.length + '</b></div>' +
          dets.slice(0, 8).map(function (d) {
            return '<div class="pred"><span>' + (state.classes[d.classId] || d.classId) + '</span><b>' + d.score.toFixed(3) + '</b></div>';
          }).join('');
        log('定位结果：' + dets.length + ' 个目标');
      } else {
        var h = out.shape[1], w = out.shape[2];
        var logits = tf.image.resizeBilinear(out, [state.size, state.size]);
        var cls = logits.argMax(-1).dataSync();
        logits.dispose(); out.dispose();
        var data = new Uint8ClampedArray(state.size * state.size * 4);
        var counts = new Array(state.nc).fill(0);
        for (var i = 0; i < cls.length; i++) {
          var c = cls[i]; counts[c]++;
          var col = PALETTE[c % PALETTE.length];
          var n = parseInt(col.slice(1), 16);
          data[i * 4] = (n >> 16) & 255; data[i * 4 + 1] = (n >> 8) & 255; data[i * 4 + 2] = n & 255;
          data[i * 4 + 3] = c === 0 ? 0 : 150;
        }
        var tmp = document.createElement('canvas');
        tmp.width = tmp.height = state.size;
        tmp.getContext('2d').putImageData(new ImageData(data, state.size, state.size), 0, 0);
        var ctx2 = canvas.getContext('2d');
        ctx2.drawImage(tmp, 0, 0, canvas.width, canvas.height);
        state.lastMaskCanvas = tmp;
        $('result').innerHTML = counts.map(function (n, c) {
          if (!n) return '';
          return '<div class="pred"><span>' + (state.classes[c] || c) + '</span><b>' + (n / cls.length * 100).toFixed(1) + '%</b></div>';
        }).join('');
        log('分割结果：前景占比 ' + ((1 - counts[0] / cls.length) * 100).toFixed(1) + '%');
      }
      status('推理完成');
      if ($('saveMaskBtn')) $('saveMaskBtn').style.display = state.task === 'segment' ? '' : 'none';
      if (bmp.close && state.task !== 'segment') bmp.close();
    } catch (e) {
      console.error(e);
      log('推理失败：' + e.message, 'bad');
      status('推理失败');
    }
  }

  // ---------------- 模型保存 / 加载 ----------------
  async function saveModel() {
    try {
      if (!state.model) throw new Error('当前没有可保存的模型');
      var entries = state.model.stateEntries();
      var total = 0;
      entries.forEach(function (e) { total += e.tensor.size; });
      var buf = new Float32Array(total), off = 0;
      var meta = [];
      for (var i = 0; i < entries.length; i++) {
        var d = await entries[i].tensor.data();
        buf.set(d, off);
        meta.push({ name: entries[i].name, shape: entries[i].tensor.shape, trainable: entries[i].trainable });
        off += d.length;
      }
      var manifest = {
        format: 'yolo26-tfjs-web', version: 1, task: state.task,
        scale: ($('scale') && $('scale').value) || 'n', nc: state.nc, size: state.size,
        classes: state.classes, config: state.configText, entries: meta,
      };
      download('yolo26-' + state.task + '-manifest.json', new Blob([JSON.stringify(manifest, null, 2)], { type: 'application/json' }));
      download('yolo26-' + state.task + '-weights.bin', new Blob([buf.buffer], { type: 'application/octet-stream' }));
      log('模型已导出：manifest.json + weights.bin（' + (total * 4 / 1048576).toFixed(2) + ' MB）', 'ok');
    } catch (e) {
      log('导出失败：' + e.message, 'bad');
    }
  }

  function download(name, blob) {
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }

  async function loadModel(files) {
    try {
      var manifestFile = Array.from(files).filter(function (f) { return /manifest\.json$/i.test(f.name) || /\.json$/i.test(f.name); })[0];
      var weightsFile = Array.from(files).filter(function (f) { return /\.bin$/i.test(f.name); })[0];
      if (!manifestFile || !weightsFile) throw new Error('请选择 manifest.json 与 weights.bin');
      var manifest = JSON.parse(await manifestFile.text());
      if (manifest.format !== 'yolo26-tfjs-web') throw new Error('不是本工作台导出的模型');
      state.task = manifest.task;
      state.size = manifest.size || state.size;
      state.classes = manifest.classes || [];
      state.configText = manifest.config || '';
      document.body.setAttribute('data-task', state.task);
      if ($('taskLabel')) $('taskLabel').textContent = TASK_CFG[state.task].title;
      if ($('size')) $('size').value = String(state.size);
      if (!state.configText) await loadConfigText();
      if (state.model) state.model.dispose();
      state.model = null;
      buildModel();
      state.model.setTraining(false);
      var raw = new Float32Array(await weightsFile.arrayBuffer());
      var entries = state.model.stateEntries();
      if (entries.length !== manifest.entries.length) throw new Error('参数数量不匹配');
      var off = 0;
      for (var i = 0; i < entries.length; i++) {
        var n = 1;
        manifest.entries[i].shape.forEach(function (s) { n *= s; });
        var t = tf.tensor(raw.subarray(off, off + n), manifest.entries[i].shape);
        entries[i].tensor.assign(t);
        t.dispose();
        off += n;
      }
      renderDataset();
      if ($('modelInfo')) $('modelInfo').textContent = '已加载 YOLO26' + manifest.scale + ' · ' + state.model.numParams().toLocaleString() + ' 参数';
      log('模型已加载：' + state.task + ' / ' + state.classes.length + ' 类', 'ok');
      status('模型已加载');
    } catch (e) {
      log('模型加载失败：' + e.message, 'bad');
    }
  }

  // ---------------- 内置演示数据 ----------------
  function makeDemo() {
    var size = state.size;
    var labels = ['红色圆形', '蓝色方块'];
    var samples = [];
    for (var i = 0; i < 16; i++) {
      var canvas = document.createElement('canvas');
      canvas.width = canvas.height = size;
      var ctx = canvas.getContext('2d', { willReadFrequently: true });
      ctx.fillStyle = '#f3f4f6'; ctx.fillRect(0, 0, size, size);
      var cls = i % 2;
      var cx = size * (0.3 + 0.4 * ((i * 7) % 11) / 10);
      var cy = size * (0.3 + 0.4 * ((i * 5) % 13) / 12);
      var r = size * (0.12 + 0.05 * (i % 3));
      ctx.fillStyle = cls === 0 ? '#ef4444' : '#3b82f6';
      ctx.beginPath();
      if (cls === 0) ctx.arc(cx, cy, r, 0, Math.PI * 2); else ctx.rect(cx - r, cy - r, r * 2, r * 2);
      ctx.fill();
      var data = DataLoader.toUint8(canvas, size);
      var name = 'demo_' + i + '.png';
      if (state.task === 'classify') {
        samples.push({ name: name, label: labels[cls], labelIndex: cls, data: data, splitKey: 'demo:' + i });
      } else if (state.task === 'locate') {
        samples.push({
          name: name, width: size, height: size, data: data, splitKey: 'demo:' + i,
          boxes: [{ x: (cx - r) / size, y: (cy - r) / size, w: 2 * r / size, h: 2 * r / size, classId: cls }],
        });
      } else {
        var mask = new Uint8Array(size * size);
        var color = cls + 1;
        var mx1 = Math.floor(cx - r), my1 = Math.floor(cy - r), mx2 = Math.ceil(cx + r), my2 = Math.ceil(cy + r);
        for (var y = Math.max(0, my1); y < Math.min(size, my2); y++) {
          for (var x = Math.max(0, mx1); x < Math.min(size, mx2); x++) {
            var inShape = cls === 0
              ? (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r
              : (x >= cx - r && x <= cx + r && y >= cy - r && y <= cy + r);
            if (inShape) mask[y * size + x] = color;
          }
        }
        samples.push({ name: name, width: size, height: size, data: data, mask: mask, splitKey: 'demo:' + i });
      }
    }
    state.classes = state.task === 'segment' ? ['背景'].concat(labels) : labels;
    state.samples = samples;
    var split = DataLoader.splitSamples(samples, { mode: 'auto', task: state.task, testRatio: 0.2, seed: 20261213 });
    state.train = split.train; state.val = split.val;
    if (!state.val.length) state.val = state.train.slice(0, 1);
    state.decodedSize = size;
    renderDataset();
    log('已载入演示数据：16 张合成图，' + state.classes.length + ' 类', 'ok');
    status('演示数据就绪');
  }

  // ---------------- 后端 ----------------
  async function initBackend() {
    if (!computeInitPromise) {
      computeInitPromise = ComputeDevice.init({
        backend: 'backend', device: 'computeDevice', status: 'computeDeviceStatus', onLog: log
      });
    }
    await computeInitPromise;
    var result = await ComputeDevice.activate({ backend: $('backend').value, device: $('computeDevice').value });
    log('计算后端：' + result.backend + '；设备：' + result.device.label);
    return result;
  }

  function computeSelectionChanged() {
    if (state.running) return;
    if (state.model) {
      var message = '计算设备将在下次训练时应用，当前模型仍可用于推理';
      $('computeDeviceStatus').textContent = message;
      log(message);
      return;
    }
    initBackend().catch(function (e) {
      log('计算设备初始化失败：' + e.message, 'bad');
      status('计算设备初始化失败');
    });
  }

  function bind() {
    initTask();
    $('startBtn').addEventListener('click', train);
    $('pauseBtn').addEventListener('click', function () {
      state.paused = !state.paused;
      $('pauseBtn').textContent = state.paused ? '继续' : '暂停';
    });
    $('stopBtn').addEventListener('click', function () { state.stop = true; });
    $('inferBtn').addEventListener('click', infer);
    $('saveBtn').addEventListener('click', saveModel);
    $('folderInput').addEventListener('change', function () { loadLocal(this); });
    $('demoBtn').addEventListener('click', makeDemo);
    $('modelInput').addEventListener('change', function () { loadModel(this.files); });
    $('imageInput').addEventListener('change', function () {
      var f = this.files && this.files[0];
      if (!f) return;
      DataLoader.loadBitmap(f).then(function (bmp) {
        if (state.inferenceBitmap && state.inferenceBitmap.close) state.inferenceBitmap.close();
        state.inferenceBitmap = bmp;
        drawBase(bmp);
        status('已载入图片，点击开始推理');
      });
    });
    if ($('datasetBtn')) $('datasetBtn').addEventListener('click', loadDatasetFromServer);
    if ($('saveMaskBtn')) $('saveMaskBtn').addEventListener('click', function () {
      if (!state.lastMaskCanvas) return;
      state.lastMaskCanvas.toBlob(function (b) { download('yolo26-segment-mask.png', b); });
    });
    $('backend').addEventListener('change', computeSelectionChanged);
    $('computeDevice').addEventListener('change', computeSelectionChanged);
    initBackend().then(function () {
      initDatasetPicker();
      if (window.parent && window.parent !== window) {
        window.parent.postMessage({ type: 'yolo26-ready', task: state.task, backend: tf.getBackend() }, '*');
      }
    }).catch(function (e) {
      log('计算设备初始化失败：' + e.message, 'bad');
      status('计算设备初始化失败');
    });
    log('工作台就绪：' + TASK_CFG[state.task].title + '。请加载数据集（本地目录或数据集管理器）。');
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind);
  else bind();
})();
