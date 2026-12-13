/* 训练断点恢复：保存 / 恢复模型权重、优化器状态与训练历史到服务端 data/checkpoints/ */
(function () {
  "use strict";

  // ---------- URL / 鉴权 ----------
  function getToken() {
    try { return new URLSearchParams(location.search).get("token") || ""; } catch (e) { return ""; }
  }
  function authHeaders(extra) {
    var h = { "Content-Type": "application/json" };
    var t = getToken();
    if (t) h["X-Token"] = t;
    if (extra) for (var k in extra) h[k] = extra[k];
    return h;
  }
  function apiUrl(path) {
    var t = getToken();
    return t ? path + (path.indexOf("?") >= 0 ? "&" : "?") + "token=" + encodeURIComponent(t) : path;
  }

  // ---------- 编码工具 ----------
  function abToBase64(buffer) {
    var bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    var binary = "", chunk = 0x8000;
    for (var i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
  }
  function base64ToAb(b64) {
    var binary = atob(b64), bytes = new Uint8Array(binary.length);
    for (var i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes.buffer;
  }
  function typedArrayToBase64(arr) {
    var u8 = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
    return abToBase64(u8);
  }
  function base64ToTypedArray(b64, dtype) {
    var buf = base64ToAb(b64);
    if (dtype === "int32") return new Int32Array(buf);
    if (dtype === "bool" || dtype === "boolean") return new Uint8Array(buf);
    return new Float32Array(buf);
  }

  // ---------- 同步 SHA-1（指纹，不依赖 secure context） ----------
  function utf8Bytes(str) {
    var out = [], i, c, c2, cp;
    for (i = 0; i < str.length; i++) {
      c = str.charCodeAt(i);
      if (c < 0x80) out.push(c);
      else if (c < 0x800) { out.push(0xC0 | (c >> 6)); out.push(0x80 | (c & 0x3F)); }
      else if (c < 0xD800 || c >= 0xE000) { out.push(0xE0 | (c >> 12)); out.push(0x80 | ((c >> 6) & 0x3F)); out.push(0x80 | (c & 0x3F)); }
      else {
        i++; c2 = str.charCodeAt(i);
        cp = 0x10000 + (((c & 0x3FF) << 10) | (c2 & 0x3FF));
        out.push(0xF0 | (cp >> 18)); out.push(0x80 | ((cp >> 12) & 0x3F));
        out.push(0x80 | ((cp >> 6) & 0x3F)); out.push(0x80 | (cp & 0x3F));
      }
    }
    return new Uint8Array(out);
  }
  function sha1Hex(str) {
    function rotl(n, c) { return (n << c) | (n >>> (32 - c)); }
    var msg = utf8Bytes(str), l = msg.length;
    var buf = new Uint8Array((((l + 9 + 63) >> 6) << 6));
    buf.set(msg); buf[l] = 0x80;
    var dv = new DataView(buf.buffer);
    dv.setUint32(buf.length - 4, (l * 8) >>> 0, false);
    var w = new Uint32Array(80);
    var h0 = 0x67452301, h1 = 0xEFCDAB89, h2 = 0x98BADCFE, h3 = 0x10325476, h4 = 0xC3D2E1F0;
    for (var i = 0; i < buf.length; i += 64) {
      var j, t;
      for (j = 0; j < 16; j++) w[j] = dv.getUint32(i + j * 4, false);
      for (j = 16; j < 80; j++) { t = w[j - 3] ^ w[j - 8] ^ w[j - 14] ^ w[j - 16]; w[j] = rotl(t, 1); }
      var a = h0, b = h1, c = h2, d = h3, e = h4, f, k, temp;
      for (j = 0; j < 80; j++) {
        if (j < 20) { f = (b & c) | ((~b) & d); k = 0x5A827999; }
        else if (j < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1; }
        else if (j < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDC; }
        else { f = b ^ c ^ d; k = 0xCA62C1D6; }
        temp = (rotl(a, 5) + f + e + k + w[j]) | 0;
        e = d; d = c; c = rotl(b, 30); b = a; a = temp;
      }
      h0 = (h0 + a) | 0; h1 = (h1 + b) | 0; h2 = (h2 + c) | 0; h3 = (h3 + d) | 0; h4 = (h4 + e) | 0;
    }
    function hex(n) { var s = (n >>> 0).toString(16); return ("00000000" + s).slice(-8); }
    return hex(h0) + hex(h1) + hex(h2) + hex(h3) + hex(h4);
  }

  // ---------- 指纹 / runId ----------
  function splitDescriptor(plan, mode, testRatio, seed) {
    plan = plan || {};
    var m = mode || plan.mode || "auto";
    var r = (testRatio === undefined || testRatio === null)
      ? (typeof plan.testRatio === "number" ? plan.testRatio : 0.2)
      : testRatio;
    var s = seed || plan.seed || 20261202;
    var trainKeys = (plan.trainKeys || []).slice().sort();
    var testKeys = (plan.testKeys || []).slice().sort();
    var hashRatio = m === "manual" ? "manual" : r;
    return {
      mode: m,
      testRatio: m === "manual" ? null : r,
      seed: s,
      trainCount: trainKeys.length,
      testCount: testKeys.length,
      trainHash: "sha1:" + sha1Hex(trainKeys.join("\n")),
      testHash: "sha1:" + sha1Hex(testKeys.join("\n")),
      splitHash: "sha1:" + sha1Hex([m, hashRatio, s, trainKeys.join("\n"), testKeys.join("\n")].join("|"))
    };
  }
  function fingerprint(info, plan) {
    var samples = (info && info.samples) || [];
    var names = [];
    for (var i = 0; i < samples.length; i++) {
      var n = samples[i] && samples[i].name;
      if (n) names.push(String(n));
    }
    names.sort();
    var classes = (info && info.classes) ? info.classes.slice() : [];
    var counts = (info && info.counts) ? info.counts.slice() : classes.map(function () { return 0; });
    var result = {
      sampleCount: samples.length,
      classes: classes,
      classCounts: counts,
      fileNamesHash: "sha1:" + sha1Hex(names.join("\n"))
    };
    if (plan) result.split = plan.descriptor || splitDescriptor(plan, plan.mode, plan.testRatio, plan.seed);
    return result;
  }
  function runId(task, arch, info, plan) {
    var fp = fingerprint(info, plan);
    var short = fp.fileNamesHash.replace(/^sha1:/, "").slice(0, 8);
    var base = String(task || "classify") + "-" + String(arch || "cnn") + "-" + short;
    if (!plan || plan.mode === "auto") return base;
    return base + "-" + fp.split.splitHash.replace(/^sha1:/, "").slice(0, 8);
  }
  function fingerprintMatches(a, b) {
    if (!a || !b) return false;
    if (a.sampleCount !== b.sampleCount) return false;
    if ((a.fileNamesHash || "") !== (b.fileNamesHash || "")) return false;
    if (b.split) return !!(a.split && a.split.splitHash === b.split.splitHash);
    // 旧断点没有 split：只允许当前“自动 + 默认种子 + 默认 8:2”按旧规则匹配
    if (!a.split) return true;
    return a.split.mode === "auto" && Number(a.split.testRatio) === 0.2 && Number(a.split.seed) === 20261202;
  }

  // ---------- 早停状态（从 history 推导，仅供 manifest 展示） ----------
  function computeEarlyStop(history, metricField) {
    var best = -1, bad = 0;
    (history || []).forEach(function (rec) {
      var v = rec[metricField];
      if (typeof v !== "number" || isNaN(v)) return;
      if (v > best + 1e-4) { best = v; bad = 0; } else bad++;
    });
    return { bestMetric: best < 0 ? null : best, badEpochs: bad };
  }

  // ---------- 优化器序列化 ----------
  // tf.train.* 的 getWeights()/setWeights() 是异步的，且元素为 { name, tensor }
  function optimizerTensorOf(entry) {
    if (!entry) return null;
    var t = entry.tensor || entry.value || entry;
    return (t && typeof t.dataSync === "function") ? t : null;
  }
  async function serializeOptimizer(model) {
    var opt = model && model.optimizer;
    if (!opt || typeof opt.getWeights !== "function") return null;
    var list;
    try { list = await opt.getWeights(); } catch (e) { return null; }
    if (!list) return null;
    if (!Array.isArray(list)) list = Array.prototype.slice.call(list);
    if (!list.length) return null;
    var type = "unknown";
    try { type = (opt.constructor && opt.constructor.name) || (opt.className) || "unknown"; } catch (e) { /* ignore */ }
    var weights = [];
    for (var i = 0; i < list.length; i++) {
      // 优化器内部槽变量由它自己持有，不能在这里 dispose
      var t = optimizerTensorOf(list[i]);
      if (!t) continue;
      var arr = t.dataSync();
      var isVar = typeof tf.Variable === "function" && t instanceof tf.Variable;
      if (!isVar) { try { t.dispose(); } catch (e2) { /* ignore */ } } // 迭代计数张量是临时创建的，可以释放
      weights.push({
        name: list[i].name || t.name || ("opt_" + i),
        dtype: t.dtype,
        shape: t.shape.slice(),
        dataBase64: typedArrayToBase64(arr)
      });
    }
    if (!weights.length) return null;
    return { type: type, weights: weights };
  }
  function shapesMatch(cur, saved) {
    if (!cur || !saved || cur.length !== saved.length) return false;
    for (var i = 0; i < cur.length; i++) {
      var a = cur[i], b = saved[i];
      if (!a || !b || a.dtype !== b.dtype) return false;
      var sa = a.shape, sb = b.shape;
      if (!sa || !sb || sa.length !== sb.length) return false;
      for (var j = 0; j < sa.length; j++) if (sa[j] !== sb[j]) return false;
    }
    return true;
  }

  // ---------- manifest 组装 ----------
  function buildManifest(state, runId, ctx, parts) {
    ctx = ctx || {};
    var info = state.info || {};
    var cfg = ctx.config || {};
    var history = state.history || [];
    var primaryMetric = ctx.primaryMetric;
    var es = primaryMetric ? computeEarlyStop(history, primaryMetric) : { bestMetric: null, badEpochs: 0 };
    return {
      runId: runId,
      task: ctx.task,
      arch: ctx.arch,
      detArch: ctx.detArch,
      segArch: ctx.segArch,
      inputSize: cfg.inputSize,
      classes: info.classes ? info.classes.slice() : [],
      classCount: (info.classes || []).length,
      config: {
        lr: cfg.lr, batch: cfg.batch, epochs: cfg.epochs, patience: cfg.patience,
        seed: cfg.seed, classWeights: cfg.classWeights, counts: cfg.counts ? cfg.counts.slice() : [],
        vit: cfg.vit || null, nanodet: cfg.nanodet || null,
        dataSplit: ctx.dataSplit || null,
        heatmapPreview: cfg.heatmapPreview || null
      },
      loss: ctx.loss || null,
      metrics: ctx.metrics || [],
      startEpoch: history.length,
      history: history.slice(),
      bestMetric: es.bestMetric,
      badEpochs: es.badEpochs,
      dataFingerprint: ctx.dataFingerprint || null,
      modelTopology: parts.modelTopology,
      weightsSpecs: parts.weightsSpecs,
      backend: (typeof tf !== "undefined" && tf.getBackend) ? tf.getBackend() : "",
      tfjsVersion: (typeof tf !== "undefined" && tf.version && tf.version.tfjs) ? tf.version.tfjs : "",
      status: ctx.status || "training"
    };
  }

  // ---------- 服务端通信 ----------
  async function list() {
    var resp = await fetch(apiUrl("/api/checkpoints"), { method: "GET", headers: authHeaders() });
    var data = await resp.json().catch(function () { return {}; });
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    return data.checkpoints || [];
  }
  async function get(runId) {
    var resp = await fetch(apiUrl("/api/checkpoints/" + encodeURIComponent(runId)), { method: "GET", headers: authHeaders() });
    if (resp.status === 404) return null;
    var data = await resp.json().catch(function () { return {}; });
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    return data;
  }
  async function del(runId) {
    var resp = await fetch(apiUrl("/api/checkpoints/" + encodeURIComponent(runId)), { method: "DELETE", headers: authHeaders() });
    var data = await resp.json().catch(function () { return {}; });
    if (!resp.ok && resp.status !== 404) throw new Error(data.error || ("HTTP " + resp.status));
    return data;
  }
  async function setStatus(runId, status) {
    var resp = await fetch(apiUrl("/api/checkpoints/" + encodeURIComponent(runId) + "/status"), {
      method: "POST", headers: authHeaders(), body: JSON.stringify({ status: status })
    });
    var data = await resp.json().catch(function () { return {}; });
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    return data;
  }
  function setStatusBeacon(runId, status) {
    try {
      if (typeof navigator === "undefined" || !navigator.sendBeacon) return false;
      var body = JSON.stringify({ status: status });
      var blob = new Blob([body], { type: "application/json" });
      return navigator.sendBeacon(apiUrl("/api/checkpoints/" + encodeURIComponent(runId) + "/status"), blob);
    } catch (e) { return false; }
  }

  async function save(state, runId, ctx) {
    if (!state || !state.model) throw new Error("没有可保存的模型");
    var artifacts;
    await state.model.save(tf.io.withSaveHandler(function (a) {
      artifacts = a;
      return Promise.resolve({ modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON" } });
    }));
    var parts = { modelTopology: artifacts.modelTopology, weightsSpecs: artifacts.weightSpecs };
    var weightsBase64 = abToBase64(artifacts.weightData);
    var optimizer = await serializeOptimizer(state.model);
    var manifest = buildManifest(state, runId, ctx, parts);
    var body = { runId: runId, manifest: manifest, weightsBase64: weightsBase64, optimizer: optimizer || {}, status: (ctx && ctx.status) || "training" };
    var resp = await fetch(apiUrl("/api/checkpoints"), { method: "POST", headers: authHeaders(), body: JSON.stringify(body) });
    var data = await resp.json().catch(function () { return {}; });
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    return data;
  }

  // ---------- 恢复 ----------
  async function restoreOptimizer(model, savedOpt, savedWeights, opts) {
    opts = opts || {};
    var logFn = opts.log || function () { };
    var makeBatch = opts.makeDummyBatch;
    if (!makeBatch || typeof model.trainOnBatch !== "function") return false;
    var batch = null;
    try { batch = makeBatch(); } catch (e) { logFn("构造 dummy batch 失败：" + e.message); return false; }
    if (!batch) return false;
    try {
      await model.trainOnBatch(batch.xs, batch.ys);
    } catch (e) {
      logFn("优化器槽变量触发失败：" + e.message);
      return false;
    } finally {
      try { batch.xs.dispose(); } catch (e) { /* ignore */ }
      try { batch.ys.dispose(); } catch (e) { /* ignore */ }
    }
    var savedWeightsList = (savedOpt && savedOpt.weights) || [];
    var curList;
    try { curList = await model.optimizer.getWeights(); } catch (e) { logFn("读取优化器权重失败：" + e.message); return false; }
    if (!curList) curList = [];
    if (!Array.isArray(curList)) curList = Array.prototype.slice.call(curList);
    var curSpecs = curList.map(function (it) {
      var t = optimizerTensorOf(it);
      return t ? { dtype: t.dtype, shape: t.shape } : null;
    }).filter(Boolean);
    if (!shapesMatch(curSpecs, savedWeightsList)) {
      logFn("优化器权重形状不匹配，放弃优化器恢复（续训曲线可能有轻微偏移）");
      return false;
    }
    var vars = [];
    try {
      for (var i = 0; i < savedWeightsList.length; i++) {
        var o = savedWeightsList[i];
        var data = base64ToTypedArray(o.dataBase64, o.dtype);
        vars.push({ name: o.name || ("opt_" + i), tensor: tf.variable(tf.tensor(data, o.shape, o.dtype), true, o.name || ("opt_" + i)) });
      }
      await model.optimizer.setWeights(vars);
    } catch (e) {
      logFn("恢复优化器权重失败：" + e.message);
      vars.forEach(function (v) { try { v.tensor.dispose(); } catch (e2) { /* ignore */ } });
      return false;
    }
    // 优化器槽变量与这些 Variable 共享底层数据，必须保持引用避免被提前释放
    model.__optimizerVars = (model.__optimizerVars || []).concat(vars.map(function (v) { return v.tensor; }));
    // 用保存的权重覆盖，消除 dummy step 对模型权重的影响
    try { model.setWeights(savedWeights); } catch (e) { logFn("恢复模型权重失败：" + e.message); }
    return true;
  }

  async function apply(state, cp, opts) {
    opts = opts || {};
    var logFn = opts.log || function () { };
    var manifest = cp.manifest || {};
    // 1. 重建同结构模型
    var model = await opts.buildModel(cp);
    state.model = model;
    // 2. 载入模型权重
    var loaded = await tf.loadLayersModel(tf.io.fromMemory({
      modelTopology: manifest.modelTopology,
      weightSpecs: manifest.weightsSpecs,
      weightData: base64ToAb(cp.weightsBase64)
    }));
    // 复制权重后立即释放临时模型，避免后续 dispose 把仍要用的张量一起释放
    var savedWeights = loaded.getWeights().map(function (t) { return tf.keep(t.clone()); });
    loaded.dispose();
    model.setWeights(savedWeights);
    // 3. 恢复优化器状态
    var restoredOpt = false;
    var opt = cp.optimizer;
    if (opt && opt.weights && opt.weights.length) {
      restoredOpt = await restoreOptimizer(model, opt, savedWeights, opts);
    } else {
      logFn("断点不含优化器状态，将以新动量续训（曲线可能有轻微偏移）");
    }
    savedWeights.forEach(function (t) { try { t.dispose(); } catch (e) { /* ignore */ } });
    // 4. 恢复训练状态
    state.history = (manifest.history || []).slice();
    state.paused = true;
    state.running = false;
    state.stop = false;
    return { restoredOptimizer: restoredOpt, startEpoch: state.history.length };
  }

  window.Checkpoint = {
    abToBase64: abToBase64,
    base64ToAb: base64ToAb,
    fingerprint: fingerprint,
    splitDescriptor: splitDescriptor,
    runId: runId,
    fingerprintMatches: fingerprintMatches,
    computeEarlyStop: computeEarlyStop,
    list: list,
    get: get,
    delete: del,
    setStatus: setStatus,
    setStatusBeacon: setStatusBeacon,
    save: save,
    apply: apply
  };
})();
