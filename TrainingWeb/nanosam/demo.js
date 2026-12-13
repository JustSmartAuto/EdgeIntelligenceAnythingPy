// 浏览器 Demo：NanoSAM/MobileSAM 提示式分割（WebGPU 优先，回退 WebGL/CPU）
//   - 点提示 / 框提示交互，编码一次后仅跑解码器
//   - 与 PyTorch 参考输出逐项对齐（scripts/export_reference.py 的产物）
//   - 集成版：权重复用 ../models/nanosam，默认由用户选择本地图片
/* global tf, NanoSAM */
(function () {
  'use strict';

  const IMG_URL = '';   // 集成版不依赖示例图，未选择文件时等待用户上传
  let pendingFile = null;
  const BOX_DEFAULT = [100, 100, 850, 759];   // 参考脚本使用的 XYXY

  const state = {
    store: null,
    baseImageData: null,      // 原图 ImageData（只读底图）
    pixels: null,             // 缩放到 inputSize 的 RGB
    originalSize: null,       // [h,w]
    inputSize: null,          // [h,w]
    features: null,
    ref: null,
    refFeatures: null,
    refLowRes: null,
    refMasks: null,
    refInfo: null,
    prompts: { points: [], box: null },
    last: null,
    encMs: 0,
    decMs: 0,
    backend: '',
    ready: false,
  };

  const el = {};
  function bind() {
    ['status', 'backend', 'timing', 'metrics', 'mask-bars', 'a-feat', 'a-feat-mean', 'a-low',
      'a-dec', 'a-scores', 'a-iou', 'align-hint', 'm-enc', 'm-dec', 'm-feat', 'm-scores', 'm-area',
      'btn-clear', 'btn-box', 'btn-align', 'stage-canvas', 'align', 'file'].forEach((id) => {
      el[id.replace(/-([a-z])/g, (m, c) => c.toUpperCase())] = document.getElementById(id);
    });
    el.canvas = el.stageCanvas;
  }

  function setStatus(text, ok) {
    el.status.textContent = text;
    el.status.className = ok === true ? 'ok' : ok === false ? 'bad' : '';
    console.log('[nanosam]', text);
  }

  function fmt(n, digits = 4) {
    if (n === null || n === undefined || Number.isNaN(n)) return '-';
    return Number(n).toFixed(digits);
  }

  // ---------- 数据加载 ----------
  async function setupBackend() {
    const prefer = ['webgpu', 'webgl', 'cpu'];
    for (const name of prefer) {
      try {
        await tf.setBackend(name);
        await tf.ready();
        state.backend = tf.getBackend();
        el.backend.textContent = state.backend;
        return;
      } catch (e) {
        console.warn(`后端 ${name} 不可用:`, e.message);
      }
    }
    throw new Error('没有可用的 TF.js 后端');
  }

  async function fetchBuffer(url) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`加载失败 ${url}: ${resp.status}`);
    return resp.arrayBuffer();
  }

  async function loadImage() {
    const img = await new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error('图像加载失败，请重新选择本地图片'));
      im.src = pendingFile ? URL.createObjectURL(pendingFile) : IMG_URL;
    });
    const h = img.naturalHeight;
    const w = img.naturalWidth;
    state.originalSize = [h, w];
    state.inputSize = NanoSAM.Sam.getPreprocessShape(h, w);

    el.canvas.width = w;
    el.canvas.height = h;
    const ctx = el.canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);
    state.baseImageData = ctx.getImageData(0, 0, w, h);

    // 缩放到模型输入尺寸（ResizeLongestSide.apply_image）
    const off = document.createElement('canvas');
    off.width = state.inputSize[1];
    off.height = state.inputSize[0];
    const octx = off.getContext('2d', { willReadFrequently: true });
    octx.drawImage(img, 0, 0, off.width, off.height);
    const data = octx.getImageData(0, 0, off.width, off.height).data;
    const rgb = new Uint8Array(off.width * off.height * 3);
    for (let i = 0, p = 0; i < data.length; i += 4, p += 3) {
      rgb[p] = data[i];
      rgb[p + 1] = data[i + 1];
      rgb[p + 2] = data[i + 2];
    }
    state.pixels = rgb;
  }

  function notifyParent(type, data) {
    if (window.parent === window) return;
    try {
      window.parent.postMessage(Object.assign({ type: type, tool: 'nanosam' }, data || {}), '*');
    } catch (e) { /* ignore */ }
  }

  async function applyImageFile(file) {
    pendingFile = file || pendingFile;
    setStatus('载入图像...');
    await loadImage();
    state.prompts = { points: [], box: null };
    state.last = null;
    el.maskBars.innerHTML = '';
    el.mScores.textContent = '-';
    el.mArea.textContent = '-';
    setStatus('编码图像（首次较慢）...');
    try {
      await encodeImage();
    } catch (e) {
      // WebGPU 设备丢失（mapAsync/Instance 失效）时自动回退 WebGL/CPU 并重载权重
      const isWebGpuError = tf.getBackend() === 'webgpu'
        && /webgpu|mapAsync|GPUBuffer|Instance|device/i.test(String(e && e.message));
      if (!isWebGpuError) throw e;
      setStatus('WebGPU 设备异常，回退 WebGL 并重新加载权重...');
      if (state.features) {
        try { state.features.dispose(); } catch (ignore) { /* 设备已失效 */ }
        state.features = null;
      }
      let switched = false;
      for (const name of ['webgl', 'cpu']) {
        try {
          await tf.setBackend(name);
          await tf.ready();
          switched = true;
          break;
        } catch (ignore) { /* 尝试下一个后端 */ }
      }
      if (!switched) throw e;
      state.backend = tf.getBackend();
      el.backend.textContent = state.backend;
      state.store = await NanoSAM.loadWeightsFromUrl('../models/nanosam', 'manifest.json', 'weights.bin');
      await encodeImage();
      notifyParent('nanosam-ready', { backend: state.backend, params: state.store.paramCount });
    }
    state.ready = true;
    setStatus(`就绪（${state.store.paramCount.toLocaleString()} 参数）`, true);
    render();
    notifyParent('nanosam-encoded', { encMs: state.encMs, backend: state.backend });
  }

  async function loadReference() {
    try {
      state.refInfo = await (await fetch('models/reference/ref.json')).json();
      state.refFeatures = new Float32Array(await fetchBuffer('models/reference/ref_features.f32'));
      state.refLowRes = new Float32Array(await fetchBuffer('models/reference/ref_lowres.f32'));
      state.refMasks = new Uint8Array(await fetchBuffer('models/reference/ref_masks.u8'));
      state.refInput = new Uint8Array(await fetchBuffer('models/reference/ref_input.u8'));
      state.ref = state.refInfo;
    } catch (e) {
      console.warn('参考数据不可用（可运行 scripts/export_reference.py 生成）:', e.message);
      state.ref = null;
    }
  }

  // ---------- 编码 / 解码 ----------
  async function encodeImage() {
    const t0 = performance.now();
    const capture = !!window.__captureStages;
    if (capture) window.__stages = {};
    const onStage = capture
      ? (name, tensor) => { window.__stages[name] = new Float32Array(tensor.dataSync()); }
      : undefined;
    state.features = NanoSAM.Sam.encode(state.store, state.pixels, state.inputSize[0], state.inputSize[1], onStage);
    await state.features.data();          // 强制同步，确保计时覆盖真实计算
    state.encMs = performance.now() - t0;
    el.mEnc.textContent = `${state.encMs.toFixed(0)} ms`;
    el.mFeat.textContent = state.features.shape.slice(1).join(' x ');
  }

  // 逐阶段与 PyTorch 中间层比对（开发期定位数值偏差用，需要 dbg_*.f32 文件）
  async function compareStages() {
    const out = {};
    for (const [name, arr] of Object.entries(window.__stages || {})) {
      let ref;
      try {
        ref = new Float32Array(await fetchBuffer(`models/reference/dbg_${name}.f32`));
      } catch (e) {
        out[name] = { error: e.message };
        continue;
      }
      let max = 0, sum = 0;
      const n = Math.min(arr.length, ref.length);
      for (let i = 0; i < n; i++) {
        const d = Math.abs(arr[i] - ref[i]);
        if (d > max) max = d;
        sum += d;
      }
      out[name] = { max, mean: sum / n, len: arr.length, refLen: ref.length };
      console.log(`[nanosam] stage ${name}: max|Δ|=${max.toExponential(3)} mean|Δ|=${(sum / n).toExponential(3)}`);
    }
    window.__stageDiffs = out;
    return out;
  }

  // 单窗口注意力内部逐算子比对（stage1 / block0 / window0）
  function setupTraceHook() {
    NanoSAM._traceHook = (prefix, ts) => {
      if (!window.__captureTrace || prefix !== 'image_encoder.layers.1.blocks.0') return;
      const grab = (t, b, s) => new Float32Array(t.slice(b, s).dataSync());
      window.__traces = {
        xn: grab(ts.xn, [0, 0, 0], [1, 49, 128]),
        q: grab(ts.q, [0, 0, 0, 0], [1, 4, 49, 32]),
        k: grab(ts.k, [0, 0, 0, 0], [1, 4, 49, 32]),
        v: grab(ts.v, [0, 0, 0, 0], [1, 4, 49, 32]),
        logits: grab(ts.logits, [0, 0, 0, 0], [1, 4, 49, 49]),
        attn: grab(ts.attn, [0, 0, 0, 0], [1, 4, 49, 49]),
        proj: grab(ts.out, [0, 0, 0], [1, 49, 128]),
      };
    };
  }

  async function compareWindowTrace() {
    const out = {};
    for (const [name, arr] of Object.entries(window.__traces || {})) {
      let ref;
      try {
        ref = new Float32Array(await fetchBuffer(`models/reference/dbgw_${name}.f32`));
      } catch (e) {
        out[name] = { error: e.message };
        continue;
      }
      let max = 0, sum = 0;
      const n = Math.min(arr.length, ref.length);
      for (let i = 0; i < n; i++) {
        const d = Math.abs(arr[i] - ref[i]);
        if (d > max) max = d;
        sum += d;
      }
      out[name] = { max, mean: sum / n, len: arr.length, refLen: ref.length };
      console.log(`[nanosam] trace ${name}: max|Δ|=${max.toExponential(3)} mean|Δ|=${(sum / n).toExponential(3)}`);
    }
    window.__windowDiffs = out;
    return out;
  }

  async function runPrompts(prompts) {
    if (!state.features) throw new Error('图像尚未编码');
    state.prompts = { points: prompts.points || [], box: prompts.box || null };
    const t0 = performance.now();
    const res = NanoSAM.Sam.predict(state.store, state.features, {
      originalSize: state.originalSize,
      inputSize: state.inputSize,
      points: state.prompts.points,
      box: state.prompts.box,
      multimask: true,
    });
    const iou = Array.from(res.iou.dataSync());
    const maskData = res.masks.dataSync();
    const lowResNHWC = res.lowRes.transpose([0, 2, 3, 1]);
    const lowRes = lowResNHWC.dataSync();
    await res.logits.data();
    state.decMs = performance.now() - t0;
    // 结果已拷到 JS 侧数组，及时释放显存
    res.logits.dispose();
    res.masks.dispose();
    res.lowRes.dispose();
    res.iou.dispose();
    lowResNHWC.dispose();
    el.mDec.textContent = `${state.decMs.toFixed(0)} ms`;
    el.timing.textContent = `编码 ${state.encMs.toFixed(0)}ms / 解码 ${state.decMs.toFixed(0)}ms`;

    const K = iou.length;
    const best = iou.indexOf(Math.max(...iou));
    const [oh, ow] = state.originalSize;
    const size = oh * ow;
    let area = 0;
    for (let i = 0; i < size; i++) area += maskData[i * K + best];

    state.last = { iou, maskData, lowRes, K, best, area, size };
    el.mScores.textContent = iou.map((v) => v.toFixed(4)).join(' / ');
    el.mArea.textContent = `${(area / size * 100).toFixed(2)}%`;

    // 三条 mask 的得分条
    el.maskBars.innerHTML = '';
    for (let k = 0; k < K; k++) {
      const row = document.createElement('div');
      row.className = `mask-row${k === best ? ' best' : ''}`;
      row.innerHTML = `<span>#${k}</span><div class="bar"><i style="width:${Math.max(0, Math.min(1, iou[k])) * 100}%"></i></div>`
        + `<span>${iou[k].toFixed(4)}</span>`;
      el.maskBars.appendChild(row);
    }

    render();
    return { iou, best, area, K };
  }

  // ---------- 渲染 ----------
  function render() {
    const ctx = el.canvas.getContext('2d');
    const [oh, ow] = state.originalSize;
    const img = new ImageData(new Uint8ClampedArray(state.baseImageData.data), ow, oh);
    if (state.last) {
      const { maskData, best, K } = state.last;
      const px = img.data;
      for (let i = 0, p = 0; i < oh * ow; i++, p += 4) {
        if (maskData[i * K + best] > 0.5) {
          px[p] = Math.round(px[p] * 0.45 + 255 * 0.55);
          px[p + 1] = Math.round(px[p + 1] * 0.45 + 64 * 0.55);
          px[p + 2] = Math.round(px[p + 2] * 0.45 + 64 * 0.55);
        }
      }
    }
    ctx.putImageData(img, 0, 0);

    // 提示可视化
    ctx.lineWidth = 3;
    for (const pt of state.prompts.points) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 0 ? 'rgba(41,121,255,.9)' : 'rgba(0,200,83,.9)';
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.stroke();
    }
    if (state.prompts.box) {
      const [x0, y0, x1, y1] = state.prompts.box;
      ctx.strokeStyle = 'rgba(255,214,0,.95)';
      ctx.lineWidth = 3;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    }
  }

  // ---------- 交互 ----------
  function canvasPoint(ev) {
    const rect = el.canvas.getBoundingClientRect();
    const x = (ev.clientX - rect.left) * (el.canvas.width / rect.width);
    const y = (ev.clientY - rect.top) * (el.canvas.height / rect.height);
    return [x, y];
  }

  function bindInteraction() {
    let dragStart = null;
    el.canvas.addEventListener('pointerdown', (ev) => {
      if (!state.ready) return;
      dragStart = canvasPoint(ev);
      el.canvas.setPointerCapture(ev.pointerId);
    });
    el.canvas.addEventListener('pointerup', (ev) => {
      if (!state.ready || !dragStart) return;
      const [x0, y0] = dragStart;
      const [x1, y1] = canvasPoint(ev);
      dragStart = null;
      const moved = Math.hypot(x1 - x0, y1 - y0);
      if (moved > 12) {
        runPrompts({ box: [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)] });
      } else {
        runPrompts({ points: [{ x: x1, y: y1, label: ev.shiftKey ? 0 : 1 }] });
      }
    });

    el.btnClear.addEventListener('click', () => {
      state.prompts = { points: [], box: null };
      state.last = null;
      render();
      el.mScores.textContent = '-';
      el.mArea.textContent = '-';
      el.maskBars.innerHTML = '';
    });

    el.btnBox.addEventListener('click', () => {
      const box = state.ref ? state.ref.box : BOX_DEFAULT;
      runPrompts({ box });
    });

    el.btnAlign.addEventListener('click', () => alignWithReference());
    el.file.addEventListener('change', async () => {
      const file = el.file.files && el.file.files[0];
      if (!file) return;
      try {
        await applyImageFile(file);
      } catch (e) {
        setStatus(`失败: ${e.message}`, false);
        notifyParent('nanosam-error', { message: e.message });
      }
    });
  }

  // ---------- 与 PyTorch 参考对齐 ----------
  async function alignWithReference() {
    if (!state.ref) await loadReference();
    if (!state.ref) {
      el.alignHint.textContent = '参考数据缺失：请先运行 python scripts/export_reference.py';
      return null;
    }
    const box = state.ref.box;
    await runPrompts({ box });

    // 1) 特征图
    const feats = state.features.dataSync();
    let maxDiff = 0, sumDiff = 0;
    const refFeat = state.refFeatures;
    const n = Math.min(feats.length, refFeat.length);
    for (let i = 0; i < n; i++) {
      const d = Math.abs(feats[i] - refFeat[i]);
      if (d > maxDiff) maxDiff = d;
      sumDiff += d;
    }
    const meanDiff = sumDiff / n;

    // 2) 低分辨率 mask logits（K=3 时逐元素比较）
    let lowDiff = null;
    const low = state.last.lowRes;
    const lowK = state.last.K;
    if (lowK * 256 * 256 === state.refLowRes.length) {
      lowDiff = 0;
      for (let i = 0; i < low.length; i++) {
        const d = Math.abs(low[i] - state.refLowRes[i]);
        if (d > lowDiff) lowDiff = d;
      }
    }

    // 3) 得分差
    const scoreDiff = state.last.iou.map((v, i) => Math.abs(v - state.ref.scores[i]));

    // 4) 掩码 IoU（与 PyTorch 阈值后掩码）
    const [oh, ow] = state.originalSize;
    const size = oh * ow;
    const ious = [];
    for (let k = 0; k < state.last.K; k++) {
      const a = new Float32Array(size);
      for (let i = 0; i < size; i++) a[i] = state.last.maskData[i * state.last.K + k];
      const b = new Uint8Array(size);
      const off = k * state.refMasks.length / state.last.K;
      for (let i = 0; i < size; i++) b[i] = state.refMasks[off + i];
      ious.push(NanoSAM.Sam.iouOfBinary(a, b));
    }

    // 5) 解码器隔离检验：把编码器换成 PyTorch 的特征，只看解码器本身的偏差
    let decoderDiff = null;
    const ownFeatures = state.features;
    try {
      const refFeatTensor = tf.tensor4d(state.refFeatures, [1, 64, 64, 256]);
      state.features = refFeatTensor;
      await runPrompts({ box });
      const low2 = state.last.lowRes;
      if (low2.length === state.refLowRes.length) {
        decoderDiff = 0;
        for (let i = 0; i < low2.length; i++) {
          const d = Math.abs(low2[i] - state.refLowRes[i]);
          if (d > decoderDiff) decoderDiff = d;
        }
      }
      refFeatTensor.dispose();
    } finally {
      state.features = ownFeatures;
      await runPrompts({ box });
    }

    el.aFeat.textContent = maxDiff.toExponential(2);
    el.aFeatMean.textContent = meanDiff.toExponential(2);
    el.aLow.textContent = lowDiff === null ? '-' : lowDiff.toFixed(4);
    el.aDec.textContent = decoderDiff === null ? '-' : decoderDiff.toFixed(4);
    el.aScores.textContent = scoreDiff.map((v) => v.toFixed(4)).join(' / ');
    el.aIou.textContent = ious.map((v) => v.toFixed(4)).join(' / ');
    const iouMin = Math.min(...ious);
    el.aIou.className = iouMin > 0.95 ? 'good' : iouMin > 0.85 ? 'mid' : 'bad';
    el.alignHint.textContent = `参考得分 ${state.ref.scores.map((v) => v.toFixed(4)).join(' / ')}`
      + `（PyTorch 编码 ${state.ref.encodeSeconds}s / 解码 ${state.ref.decodeSeconds}s）`;

    return { maxDiff, meanDiff, lowDiff, decoderDiff, scoreDiff, ious };
  }

  // ---------- 启动 ----------
  async function init() {
    bind();
    bindInteraction();
    window.addEventListener('unhandledrejection', (e) => {
      console.error('[nanosam] 未捕获异常:', (e.reason && e.reason.stack) || e.reason);
      notifyParent('nanosam-error', { message: String((e.reason && e.reason.message) || e.reason) });
    });
    try {
      setStatus('初始化 TF.js 后端...');
      await setupBackend();
      setStatus('加载权重（42MB）...');
      state.store = await NanoSAM.loadWeightsFromUrl('../models/nanosam', 'manifest.json', 'weights.bin');
      notifyParent('nanosam-ready', { backend: state.backend, params: state.store.paramCount });
      if (location.search.includes('stagedebug')) {
        window.__captureStages = true;
        window.__captureTrace = true;
        setupTraceHook();
      }
      if (pendingFile) {
        await applyImageFile(pendingFile);
      } else {
        setStatus(`权重就绪（${state.store.paramCount.toLocaleString()} 参数），请选择本地图片`, true);
      }
      window.NanoSAMApp.snapshot = () => ({
        backend: state.backend,
        encMs: state.encMs,
        decMs: state.decMs,
        params: state.store.paramCount,
        iou: state.last ? state.last.iou : null,
        area: state.last ? state.last.area : null,
        prompts: state.prompts,
      });
    } catch (e) {
      console.error(e.stack || e.message);
      setStatus(`失败: ${e.message}`, false);
      notifyParent('nanosam-error', { message: e.message });
    }
  }

  window.NanoSAMApp = {
    state,
    runPrompts,
    alignWithReference,
    compareStages,
    compareWindowTrace,
    snapshot: null,
    get ready() { return state.ready; },
  };

  init();
})();
