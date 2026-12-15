/*!
 * 页面交互：图片加载 → 前景/八边形初始化 → 训练（图推理 + 迭代变形）→ 轮廓可视化
 */
(function (global) {
  "use strict";

  var tf = global.tf;
  var PDG = global.PDG;
  var PDGImage = global.PDGImage;

  var $ = function (id) { return document.getElementById(id); };

  var state = {
    image: null,
    work: null,          // { canvas, width, height, scale }
    rgb: null,
    info: null,          // { box, extremes, mask, edge, gray }
    manualBox: null,
    net: null,
    imageTensor: null,
    coords0: null,
    targetNorm: null,
    targets: [],
    initial: [],
    contours: [],
    losses: [],
    stepsDone: 0,
    running: false,
    stopFlag: false,
    optimizer: null,
    inferMs: 0
  };

  var view = $("view");
  var ctx2d = view.getContext("2d");

  function log(message) {
    var el = $("log");
    var time = new Date().toLocaleTimeString("zh-CN", { hour12: false });
    el.textContent = "[" + time + "] " + message + "\n" + el.textContent;
    if (el.textContent.length > 24000) el.textContent = el.textContent.slice(0, 24000);
  }

  function num(id) { return Number($(id).value); }

  // ---------------- 图片与初始化 ----------------

  async function loadImageSrc(src) {
    resetTraining();
    var img = await PDGImage.loadImage(src);
    state.image = img;
    state.work = PDGImage.toWorkingCanvas(img, 640);
    state.rgb = PDGImage.readRgb(state.work.canvas);
    state.info = PDG.estimateForeground(state.rgb, state.work.width, state.work.height);
    state.manualBox = null;
    view.width = state.work.width;
    view.height = state.work.height;
    $("stage-badge").textContent = "已加载 " + state.work.width + "×" + state.work.height;
    log("图片已加载：" + state.work.width + "×" + state.work.height + "（缩放 " + (state.work.scale * 100).toFixed(0) + "%）");
    buildInitialContour();
  }

  function currentBox() {
    if (state.manualBox) return state.manualBox;
    return state.info.box;
  }

  /** 八边形初始化 + 目标边界点生成（论文 §1.1 / §1.3） */
  function buildInitialContour() {
    if (!state.info) return;
    var nodeCount = num("nodes");
    var width = state.work.width, height = state.work.height;
    var box = currentBox();

    // 有向八边形（掩码主轴）能贴合斜向目标；手动框选时退回轴对齐八边形
    var margin = Math.max(3, Math.min(24, 0.04 * Math.max(box.x2 - box.x1, box.y2 - box.y1)));
    var useFrame = !state.manualBox && state.info.frame;
    var tightOctagon = useFrame ? PDG.octagonFromFrame(state.info.frame, 0) : PDG.octagonFromBox(box, state.info.extremes);
    var initOctagon = useFrame ? PDG.octagonFromFrame(state.info.frame, margin) : PDG.octagonFromBox(PDG.inflateBox(box, 0.06, width, height), state.info.extremes);

    var tight = PDG.resamplePolygon(tightOctagon, nodeCount);
    var radius = num("radius");
    state.targets = PDG.smoothCyclic(PDG.boundaryTargets(tight, state.info.edge, width, height, radius), 5);

    state.initial = PDG.resamplePolygon(initOctagon, nodeCount);
    state.contours = [state.initial];
    state.initialDistance = PDG.meanDistance(state.initial, state.targets);

    $("m-init").textContent = state.initialDistance.toFixed(2) + " px";
    $("m-now").textContent = "—";
    $("m-loss").textContent = "—";
    $("m-steps").textContent = "0";
    $("m-time").textContent = "—";
    $("iter-range").max = 0;
    $("iter-range").value = 0;
    $("iter-label").textContent = "0";
    $("stage-badge").textContent = "八边形初始化完成（N=" + nodeCount + "）";
    log("八边形初始化：N=" + nodeCount + "，初始点距 " + state.initialDistance.toFixed(2) + " px，搜索半径 " + radius + " px");

    prepareTensors();
    draw();
    $("btn-train").disabled = false;
  }

  function disposeTensors() {
    ["imageTensor", "coords0", "targetNorm"].forEach(function (key) {
      if (state[key]) { state[key].dispose(); state[key] = null; }
    });
  }

  function prepareTensors() {
    disposeTensors();
    var width = state.work.width, height = state.work.height;
    state.imageTensor = PDGImage.rgbToTensor(state.rgb, width, height);
    state.coords0 = tf.tensor2d(PDG.toFlat(state.initial.map(function (p) { return { x: p.x / width, y: p.y / height }; })), [state.initial.length, 2]);
    state.targetNorm = tf.tensor2d(PDG.toFlat(state.targets.map(function (p) { return { x: p.x / width, y: p.y / height }; })), [state.targets.length, 2]);
  }

  /** 释放网络权重与邻域索引，避免反复换图时累积张量 */
  function disposeNetwork() {
    if (!state.net) return;
    var net = state.net;
    var release = function (layer) {
      if (layer && typeof layer.getWeights === "function") layer.getWeights().forEach(function (t) { t.dispose(); });
    };
    if (net.index) net.index.dispose();
    if (net.backbone) net.backbone.getWeights().forEach(function (t) { t.dispose(); });
    net.graphLayers.forEach(release);
    release(net.fuseLayer);
    net.headLayers.forEach(release);
    state.net = null;
    state.optimizer = null;
  }

  function ensureNetwork() {
    var width = state.work.width, height = state.work.height;
    if (state.net && state.net.inputWidth === width && state.net.inputHeight === height && state.net.nodeCount === num("nodes")) return;
    disposeNetwork();
    state.net = new PDG.ProgressiveDynamicGraph({ nodeCount: num("nodes"), layers: 8, k: 4, featureDim: 32 }).build(height, width);
    state.optimizer = tf.train.adam(num("lr"));
    $("backend").textContent = "后端：" + tf.getBackend() + " · N=" + num("nodes");
    log("网络已构建：8 层图卷积（k=4），特征维 32，输入 " + width + "×" + height);
  }

  function resetTraining() {
    state.stopFlag = true;
    state.running = false;
    state.losses = [];
    state.stepsDone = 0;
    state.contours = [];
    $("btn-train").disabled = true;
    $("btn-stop").disabled = true;
    disposeNetwork();
    disposeTensors();
    drawChart([]);
  }

  // ---------------- 训练 ----------------

  async function startTraining() {
    if (!state.rgb || !state.work) return;
    ensureNetwork();
    if (!state.imageTensor) prepareTensors();
    state.stopFlag = false;
    state.running = true;
    state.losses = [];
    state.stepsDone = 0;
    state.optimizer = tf.train.adam(num("lr"));
    var totalSteps = Math.max(1, num("steps"));
    var iterations = num("iterations");
    $("btn-train").disabled = true;
    $("btn-stop").disabled = false;
    $("stage-badge").textContent = "训练中…";
    log("开始训练：" + totalSteps + " 步，迭代变形 " + iterations + " 次，学习率 " + num("lr"));

    var stepOnce = function () {
      if (state.stopFlag || state.stepsDone >= totalSteps) return finish();
      var loss = state.net.trainStep(state.imageTensor, state.coords0, state.targetNorm, iterations, state.optimizer, 0.01);
      state.stepsDone++;
      if (!isFinite(loss)) {
        log("训练数值异常（loss=" + loss + "），已停止");
        state.stopFlag = true;
        return finish();
      }
      state.losses.push(loss);
      $("m-loss").textContent = loss.toFixed(6);
      $("m-steps").textContent = String(state.stepsDone);
      drawChart(state.losses);
      requestAnimationFrame(stepOnce);
    };
    requestAnimationFrame(stepOnce);
  }

  function finish() {
    state.running = false;
    $("btn-train").disabled = false;
    $("btn-stop").disabled = true;
    if (state.stopFlag && state.stepsDone === 0) {
      $("stage-badge").textContent = "已停止";
      return;
    }
    runInference();
  }

  function runInference() {
    if (!state.net || !state.imageTensor) return;
    var started = performance.now();
    state.contours = state.net.predict(state.imageTensor, state.coords0, num("iterations"), state.work.width, state.work.height);
    state.inferMs = performance.now() - started;
    var final = state.contours[state.contours.length - 1];
    var distance = PDG.meanDistance(final, state.targets);
    $("m-now").textContent = distance.toFixed(2) + " px";
    $("m-time").textContent = state.inferMs.toFixed(1) + " ms";
    $("iter-range").max = String(Math.max(0, state.contours.length - 1));
    $("iter-range").value = $("iter-range").max;
    $("iter-label").textContent = $("iter-range").value;
    $("stage-badge").textContent = "完成：" + state.contours.length + " 次迭代";
    log("推理完成：最终点距 " + distance.toFixed(2) + " px，耗时 " + state.inferMs.toFixed(1) + " ms");
    draw();
  }

  // ---------------- 绘制 ----------------

  function draw() {
    if (!state.work) return;
    ctx2d.clearRect(0, 0, view.width, view.height);
    ctx2d.drawImage(state.work.canvas, 0, 0);

    if ($("show-box").checked) {
      var box = currentBox();
      ctx2d.save();
      ctx2d.strokeStyle = "rgba(255, 179, 71, 0.75)";
      ctx2d.setLineDash([6, 4]);
      ctx2d.lineWidth = 1.5;
      ctx2d.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
      ctx2d.restore();
    }

    if ($("show-targets").checked && state.targets.length) {
      ctx2d.fillStyle = "rgba(99, 226, 183, 0.85)";
      state.targets.forEach(function (p) {
        ctx2d.beginPath();
        ctx2d.arc(p.x, p.y, 1.6, 0, Math.PI * 2);
        ctx2d.fill();
      });
    }

    var contours = state.contours.length ? state.contours : (state.initial.length ? [state.initial] : []);
    var selected = Number($("iter-range").value);
    contours.forEach(function (points, index) {
      if (index !== selected && index !== 0) return;
      drawPolygon(points, index === selected ? "#4f8cff" : "rgba(120, 160, 255, 0.35)", index === selected ? 2.2 : 1);
    });
    if (contours[selected]) drawVertices(contours[selected]);
  }

  function drawPolygon(points, color, width) {
    if (!points || points.length < 3) return;
    ctx2d.save();
    ctx2d.strokeStyle = color;
    ctx2d.lineWidth = width;
    ctx2d.beginPath();
    points.forEach(function (p, i) {
      if (i === 0) ctx2d.moveTo(p.x, p.y); else ctx2d.lineTo(p.x, p.y);
    });
    ctx2d.closePath();
    ctx2d.stroke();
    ctx2d.restore();
  }

  function drawVertices(points) {
    ctx2d.save();
    ctx2d.fillStyle = "rgba(79, 140, 255, 0.95)";
    points.forEach(function (p) {
      ctx2d.beginPath();
      ctx2d.arc(p.x, p.y, 1.4, 0, Math.PI * 2);
      ctx2d.fill();
    });
    ctx2d.restore();
  }

  function drawChart(losses) {
    var chart = $("chart");
    var ctx = chart.getContext("2d");
    var w = chart.width, h = chart.height;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(36,49,79,0.9)";
    ctx.lineWidth = 1;
    for (var i = 1; i < 4; i++) {
      ctx.beginPath();
      ctx.moveTo(0, (h * i) / 4);
      ctx.lineTo(w, (h * i) / 4);
      ctx.stroke();
    }
    if (!losses || losses.length < 2) return;
    var min = Math.min.apply(null, losses), max = Math.max.apply(null, losses);
    if (max - min < 1e-9) { max = min + 1e-9; }
    ctx.strokeStyle = "#4f8cff";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    losses.forEach(function (value, index) {
      var x = (index / (losses.length - 1)) * (w - 8) + 4;
      var y = h - 6 - ((value - min) / (max - min)) * (h - 14);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = "rgba(147,162,196,0.9)";
    ctx.font = "10px monospace";
    ctx.fillText("min " + min.toExponential(2), 6, 12);
    ctx.fillText("max " + max.toExponential(2), 6, h - 4);
  }

  // ---------------- 画布手动框选 ----------------

  var dragStart = null;

  view.addEventListener("mousedown", function (event) {
    if (!state.work) return;
    dragStart = { x: event.offsetX, y: event.offsetY };
  });

  view.addEventListener("mousemove", function (event) {
    if (!dragStart) return;
    var box = {
      x1: Math.min(dragStart.x, event.offsetX),
      y1: Math.min(dragStart.y, event.offsetY),
      x2: Math.max(dragStart.x, event.offsetX),
      y2: Math.max(dragStart.y, event.offsetY)
    };
    state.manualBox = box;
    draw();
  });

  view.addEventListener("mouseup", function () {
    if (!dragStart) return;
    dragStart = null;
    if (!state.manualBox) return;
    var box = state.manualBox;
    if (box.x2 - box.x1 < 6 || box.y2 - box.y1 < 6) {
      state.manualBox = null;
      log("框选过小，已忽略");
      draw();
      return;
    }
    log("手动框选：" + JSON.stringify({ x1: Math.round(box.x1), y1: Math.round(box.y1), x2: Math.round(box.x2), y2: Math.round(box.y2) }));
    resetTraining();
    buildInitialContour();
  });

  // ---------------- 事件绑定 ----------------

  $("image-select").addEventListener("change", function (event) {
    loadImageSrc(event.target.value).catch(function (error) { log("加载失败：" + error.message); });
  });

  $("file-input").addEventListener("change", function (event) {
    var file = event.target.files && event.target.files[0];
    if (!file) return;
    var url = URL.createObjectURL(file);
    loadImageSrc(url).catch(function (error) { log("加载失败：" + error.message); });
  });

  $("btn-init").addEventListener("click", function () {
    if (!state.work) { log("请先选择图片"); return; }
    resetTraining();
    buildInitialContour();
  });

  $("btn-train").addEventListener("click", function () {
    startTraining().catch(function (error) { log("训练失败：" + error.message); state.running = false; });
  });

  $("btn-stop").addEventListener("click", function () {
    state.stopFlag = true;
    log("收到停止指令");
  });

  $("btn-export").addEventListener("click", function () {
    if (!state.contours.length) { log("暂无轮廓可导出"); return; }
    var payload = {
      image: state.work.width + "x" + state.work.height,
      nodes: state.contours[0].length,
      iterations: state.contours.length,
      contours: state.contours.map(function (points) { return points.map(function (p) { return [Math.round(p.x * 100) / 100, Math.round(p.y * 100) / 100]; }); }),
      targets: state.targets.map(function (p) { return [Math.round(p.x * 100) / 100, Math.round(p.y * 100) / 100]; }),
      losses: state.losses
    };
    var blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    var link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "pdg-contours.json";
    link.click();
    log("轮廓已导出 pdg-contours.json");
  });

  $("iter-range").addEventListener("input", function (event) {
    $("iter-label").textContent = event.target.value;
    draw();
  });

  ["show-targets", "show-box"].forEach(function (id) {
    $(id).addEventListener("change", draw);
  });

  $("nodes").addEventListener("change", function () {
    if (!state.work) return;
    resetTraining();
    buildInitialContour();
  });

  $("radius").addEventListener("change", function () {
    if (!state.work) return;
    resetTraining();
    buildInitialContour();
  });

  // ---------------- 启动 ----------------

  tf.ready().then(function () {
    $("backend").textContent = "后端：" + tf.getBackend();
    log("TFJS 就绪，后端 " + tf.getBackend());
    var preset = $("image-select").value;
    return loadImageSrc(preset);
  }).catch(function (error) {
    log("初始化失败：" + error.message);
  });
})(window);
