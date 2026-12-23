// 浏览器端 PatchCore：AVIF 动画建库、逐帧推理与 MVTec AD grid 评估。
(function () {
'use strict';
const PC = window.PatchCore;

const $ = (id) => document.getElementById(id);
const state = {
  pc: null,
  store: null,
  model: null,
  image: null,
  source: null,
  sourceName: '',
  actualLabel: null,
  samples: [],
  dataset: null,
  busy: false,
  threshold: NaN,
  lastScore: null,
};

function setStatus(text) {
  $('status').textContent = text || '';
}

function postHost(type, payload) {
  try {
    if (window.parent && window.parent !== window) {
      window.parent.postMessage(Object.assign({ type: type }, payload || {}), location.origin);
    }
  } catch (error) { /* 宿主页面可能不存在 */ }
}

function setBusy(busy) {
  state.busy = busy;
  $('trainGrid').disabled = busy || !state.pc || !state.dataset;
  $('trainFile').disabled = busy || !state.pc;
  $('trainSize').disabled = busy || !state.pc;
  $('coreset').disabled = busy || !state.pc;
  $('trainLimit').disabled = busy || !state.pc;
  $('patchPool').disabled = busy || !state.pc;
  $('file').disabled = busy || !state.pc;
  $('inferSize').disabled = busy || !state.pc;
  $('sample').disabled = busy || !state.pc || !state.samples.length;
  $('run').disabled = busy || !state.pc || !state.image;
  $('gridClass').disabled = busy || !state.dataset;
  $('frame').disabled = busy || !state.source;
  $('loadFrame').disabled = busy || !state.source;
  $('randomGrid').disabled = busy || !state.dataset;
  $('evaluate').disabled = busy || !state.pc || !state.dataset;
}

async function initBackend() {
  const tf = window.tf;
  let backend = 'cpu';
  try {
    if (tf.findBackend('webgpu')) {
      await tf.setBackend('webgpu');
      backend = 'webgpu';
    } else if (tf.findBackend('webgl')) {
      await tf.setBackend('webgl');
      backend = 'webgl';
    } else {
      await tf.setBackend('cpu');
    }
  } catch (e) {
    await tf.setBackend('cpu');
    backend = 'cpu';
  }
  await tf.ready();
  $('backend').textContent = `后端: ${tf.getBackend()}`;
  return backend;
}

function canvasSourceToRGB(source, width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, width, height);
  const { data } = ctx.getImageData(0, 0, width, height);
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    rgb[i * 3] = data[i * 4];
    rgb[i * 3 + 1] = data[i * 4 + 1];
    rgb[i * 3 + 2] = data[i * 4 + 2];
  }
  return { width, height, data: rgb };
}

function drawRGB(canvas, width, height, rgb) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(width, height);
  for (let i = 0; i < width * height; i++) {
    image.data[i * 4] = rgb[i * 3];
    image.data[i * 4 + 1] = rgb[i * 3 + 1];
    image.data[i * 4 + 2] = rgb[i * 3 + 2];
    image.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
}

async function loadModel() {
  const modelResponse = await fetch('model/model.json');
  if (!modelResponse.ok) throw new Error('缺少 model.json');
  const model = await modelResponse.json();
  const backboneDir = model.backbone && model.backbone.dir ? String(model.backbone.dir) : '.';
  const backboneBase = backboneDir === '.' ? 'model/' : `model/${backboneDir.replace(/^\.?\//, '')}/`;
  const store = await PC.weights.loadFromUrl(backboneBase);
  const pc = new PC.PatchCore(store, model.params);
  const bankResponse = await fetch('model/bank.bin');
  if (!bankResponse.ok) throw new Error('缺少 bank.bin');
  const bankBuf = await bankResponse.arrayBuffer();
  pc.setBank(window.tf.tensor2d(new Float32Array(bankBuf), [model.bank.rows, model.bank.cols]));
  state.store = store;
  state.pc = pc;
  state.model = model;
  $('trainSize').options[0].textContent = `模型尺寸（${model.params.imagesize}px）`;
  $('bank').textContent = `${model.bank.rows}×${model.bank.cols}`;
}

async function loadSamples() {
  try {
    const res = await fetch('samples.json');
    if (res.ok) state.samples = await res.json();
  } catch (e) {
    state.samples = [];
  }
}

async function loadDataset() {
  const res = await fetch('dataset/grid.json');
  if (!res.ok) throw new Error('缺少内嵌 grid 数据集清单');
  state.dataset = await res.json();
  const select = $('gridClass');
  select.textContent = '';
  for (const item of state.dataset.test) {
    const option = document.createElement('option');
    option.value = item.name;
    option.textContent = `${item.name} · ${item.label ? '缺陷' : '正常'} · ${item.frames} 帧`;
    select.appendChild(option);
  }
  const testFrames = state.dataset.test.reduce((sum, item) => sum + item.frames, 0);
  $('evaluation').textContent = `Grid：${state.dataset.train.frames} 训练帧 · ${testFrames} 测试帧；尚未运行全量评估`;
}

async function sourceBlob(input) {
  if (typeof input !== 'string') return input;
  const response = await fetch(input);
  if (!response.ok) throw new Error(`读取图片失败：${input}（HTTP ${response.status}）`);
  return await response.blob();
}

function isAvif(input, blob) {
  const name = typeof input === 'string' ? input : (input.name || '');
  return /\.avif(?:$|[?#])/i.test(name) || blob.type === 'image/avif';
}

// 静态图片返回单帧 source；AVIF 优先用 ImageDecoder 选择动画轨道并逐帧解码。
async function openImageSource(input, options = {}) {
  const blob = await sourceBlob(input);
  const name = options.name || (typeof input === 'string' ? input.split('/').pop() : input.name) || '图片';
  const avif = isAvif(input, blob);
  const decoderSupported = avif && typeof window.ImageDecoder === 'function' &&
    (!window.ImageDecoder.isTypeSupported || await window.ImageDecoder.isTypeSupported('image/avif'));

  if (decoderSupported) {
    const decoder = new window.ImageDecoder({
      data: await blob.arrayBuffer(),
      type: 'image/avif',
      preferAnimation: true,
    });
    try {
      await decoder.ready;
      await decoder.tracks.ready;
      const track = decoder.tracks.selectedTrack;
      const frameCount = track ? track.frameCount : 0;
      if (!frameCount) throw new Error('AVIF 中没有可解码的图像轨道');
      if (options.expectedFrames && frameCount !== options.expectedFrames) {
        throw new Error(`AVIF 动画轨道帧数不符：期望 ${options.expectedFrames}，实际 ${frameCount}`);
      }
      let closed = false;
      return {
        name,
        frameCount,
        async decode(index) {
          if (closed) throw new Error('AVIF 解码器已关闭');
          if (index < 0 || index >= frameCount) throw new Error(`帧序号越界：${index + 1}`);
          const result = await decoder.decode({ frameIndex: index });
          try {
            const frame = result.image;
            return canvasSourceToRGB(frame, frame.displayWidth, frame.displayHeight);
          } finally {
            result.image.close();
          }
        },
        close() {
          if (!closed) {
            closed = true;
            decoder.close();
          }
        },
      };
    } catch (error) {
      decoder.close();
      throw error;
    }
  }

  if (avif && options.requireDecoder) {
    throw new Error('当前 WebView2 不支持 ImageDecoder AVIF 动画解码，请升级 WebView2 Runtime');
  }

  // 普通图片，或不支持 ImageDecoder 时的静态 AVIF/首帧回退。
  const bitmap = await createImageBitmap(blob);
  let cached = null;
  return {
    name,
    frameCount: 1,
    async decode() {
      if (!cached) cached = canvasSourceToRGB(bitmap, bitmap.width, bitmap.height);
      return cached;
    },
    close() { bitmap.close(); },
  };
}

function selectedDatasetItem() {
  return state.dataset && state.dataset.test.find((item) => item.name === $('gridClass').value);
}

function updateDecision() {
  const element = $('decision');
  if (!Number.isFinite(state.threshold) || state.lastScore === null) {
    element.textContent = '-';
    element.classList.remove('hot');
    return;
  }
  const defective = state.lastScore >= state.threshold;
  element.textContent = defective ? '缺陷' : '正常';
  element.classList.toggle('hot', defective);
}

const ALIGN = 32; // 主干共有 3 次下采样，输入边长需为 32 的整数倍

// 原图尺寸：不缩放，仅居中裁成 32 的整数倍正方形。
function originalSide(image) {
  const side = Math.floor(Math.min(image.width, image.height) / ALIGN) * ALIGN;
  if (side < ALIGN * 2) throw new Error(`图片尺寸过小：${image.width}×${image.height}`);
  return side;
}

function preprocessFor(image, mode) {
  if (mode === 'original') return PC.image.centerCrop(image, originalSide(image));
  const params = state.model.params;
  return PC.image.preprocess(image, params.resize, params.imagesize);
}

function predictImage(image) {
  const pre = preprocessFor(image, $('inferSize').value);
  const tensor = PC.image.toTensor(pre);
  let result;
  try {
    result = state.pc.predict(tensor);
  } finally {
    tensor.dispose();
  }
  return { pre, result };
}

function detectCurrent() {
  const t0 = performance.now();
  const { pre, result } = predictImage(state.image);
  const mask = result.mask.dataSync();
  result.mask.dispose();
  drawRGB($('input'), pre.width, pre.height, pre.data);
  drawRGB($('heat'), pre.width, pre.height, PC.image.overlayHeatmap(pre, mask));
  state.lastScore = result.score;
  $('score').textContent = result.score.toFixed(5);
  $('score').classList.add('hot');
  $('inputSize').textContent = `${pre.width}×${pre.height}`;
  $('grid').textContent = `${result.grid[0]}×${result.grid[1]}`;
  $('elapsed').textContent = `${(performance.now() - t0).toFixed(0)} ms`;
  updateDecision();
  return result.score;
}

async function decodeAndDetect(index) {
  const count = state.source.frameCount;
  const frameIndex = Math.max(0, Math.min(count - 1, Number(index) || 0));
  state.image = await state.source.decode(frameIndex);
  $('frame').max = String(count);
  $('frame').value = String(frameIndex + 1);
  $('frameTotal').textContent = `/ ${count} 帧`;
  const score = detectCurrent();
  const actual = state.actualLabel === null ? '' : ` · 实际${state.actualLabel ? '缺陷' : '正常'}`;
  setStatus(`${state.sourceName} · 第 ${frameIndex + 1}/${count} 帧${actual} · 分数 ${score.toFixed(5)}`);
}

async function openForTesting(input, options = {}) {
  if (state.busy) return;
  setBusy(true);
  try {
    const source = await openImageSource(input, options);
    if (state.source) state.source.close();
    state.source = source;
    state.sourceName = source.name;
    state.actualLabel = options.label === undefined ? null : options.label;
    setStatus(`正在解码 ${source.name}…`);
    await decodeAndDetect(options.frameIndex || 0);
  } catch (error) {
    console.error(error);
    setStatus(`图片解码或推理失败：${error.message}`);
  } finally {
    setBusy(false);
  }
}

async function showSelectedFrame() {
  if (state.busy || !state.source) return;
  setBusy(true);
  try {
    await decodeAndDetect(Number($('frame').value) - 1);
  } catch (error) {
    console.error(error);
    setStatus(`帧解码或推理失败：${error.message}`);
  } finally {
    setBusy(false);
  }
}

async function detect() {
  if (state.busy || !state.pc || !state.image) return;
  setBusy(true);
  try {
    const score = detectCurrent();
    setStatus(`检测完成 · 分数 ${score.toFixed(5)}`);
  } catch (error) {
    console.error(error);
    setStatus(`推理失败：${error.message}`);
  } finally {
    setBusy(false);
  }
}

async function trainFrom(input, options = {}) {
  if (state.busy || !state.pc) return;
  setBusy(true);
  let source = null;
  let candidate = null;
  let adopted = false;
  let poolTensor = null;
  try {
    source = await openImageSource(input, Object.assign({}, options, { requireDecoder: true }));
    const ratio = Number($('coreset').value);
    if (!(ratio > 0 && ratio <= 1)) throw new Error('Coreset 比例必须在 0 到 1 之间');
    const requestedLimit = Math.max(1, Number($('trainLimit').value) || source.frameCount);
    const frameCount = Math.min(source.frameCount, requestedLimit);
    const poolCap = Math.max(1000, Math.floor(Number($('patchPool').value) || 50000));
    // 原图尺寸：沿用提示帧的实际边长，使训练与后续推理保持同一输入尺度。
    const original = $('trainSize').value === 'original';

    const first = await source.decode(0);
    const params = Object.assign({}, state.model.params, {
      sampler: Object.assign({}, state.model.params.sampler, { percentage: ratio }),
    });
    if (original) {
      params.resize = 0;
      params.imagesize = originalSide(first);
    }
    candidate = new PC.PatchCore(state.store, params);

    // 高分辨率下 patch 总量远超内存，用固定上限的蓄水池按帧均匀采样。
    let pool = null;
    let dim = 0;
    let poolCount = 0;
    let seen = 0;
    let patches = 0;
    const rand = PC.weights.mulberry32(12345);

    for (let i = 0; i < frameCount; i++) {
      setStatus(`提取正常特征 ${i + 1}/${frameCount}：${source.name}`);
      const image = i === 0 ? first : await source.decode(i);
      const pre = PC.image.preprocess(image, params.resize, params.imagesize);
      const tensor = PC.image.toTensor(pre);
      let rows = 0;
      let data = null;
      try {
        const embedded = candidate.embed(tensor);
        const features = embedded.features;
        [rows, dim] = features.shape;
        data = features.dataSync();
        features.dispose();
      } finally {
        tensor.dispose();
      }
      if (!pool) pool = new Float32Array(poolCap * dim);
      for (let r = 0; r < rows; r++) {
        seen++;
        const offset = r * dim;
        let slot = -1;
        if (poolCount < poolCap) {
          slot = poolCount++;
        } else {
          const j = Math.floor(rand() * seen);
          if (j < poolCap) slot = j;
        }
        if (slot >= 0) pool.set(data.subarray(offset, offset + dim), slot * dim);
      }
      patches += rows;
      if ((i + 1) % 5 === 0 || i + 1 === frameCount) {
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }

    if (!pool || poolCount === 0) throw new Error('没有提取到任何 patch');
    const pooled = poolCount < patches ? ` → 池 ${poolCount}` : '';
    setStatus(`Coreset 建库中：${patches} 个 patch${pooled}…`);
    poolTensor = window.tf.tensor2d(pool.subarray(0, poolCount * dim), [poolCount, dim]);
    const bank = PC.sampler.run(params.sampler.method, poolTensor, params.sampler);
    candidate.setBank(bank);

    if (state.pc.bank) state.pc.bank.dispose();
    state.pc = candidate;
    adopted = true;
    state.model = Object.assign({}, state.model, {
      params,
      bank: { file: 'bank.bin', rows: bank.shape[0], cols: bank.shape[1] },
      stats: { trainImages: frameCount, patches, poolSize: poolCount, bankSize: bank.shape[0] },
    });
    // 训练用的输入尺度直接作为后续检测尺度，避免训练/推理分辨率不一致。
    $('inferSize').value = original ? 'original' : 'model';
    state.threshold = NaN;
    state.lastScore = null;
    $('bank').textContent = `${bank.shape[0]}×${bank.shape[1]}`;
    $('score').textContent = '-';
    $('decision').textContent = '-';
    $('evaluation').textContent = 'memory bank 已更新；重新运行全量评估可获得新指标';
    $('heat').getContext('2d').clearRect(0, 0, $('heat').width, $('heat').height);
    setStatus(
      `训练完成：${frameCount} 帧 · ${params.imagesize}px · ${patches} patches${pooled} · ` +
      `bank ${bank.shape[0]}×${bank.shape[1]}`
    );
    postHost('patchcore-trained', {
      frames: frameCount,
      bank: `${bank.shape[0]}×${bank.shape[1]}`,
      imagesize: params.imagesize,
    });
  } catch (error) {
    console.error(error);
    setStatus(`训练失败：${error.message}`);
    postHost('patchcore-error', { message: error.message });
  } finally {
    if (source) source.close();
    if (poolTensor) poolTensor.dispose();
    if (candidate && !adopted && candidate.bank) candidate.bank.dispose();
    setBusy(false);
  }
}

async function evaluateGrid() {
  if (state.busy || !state.dataset) return;
  setBusy(true);
  const scores = [];
  const labels = [];
  const total = state.dataset.test.reduce((sum, item) => sum + item.frames, 0);
  let completed = 0;
  try {
    for (const item of state.dataset.test) {
      const source = await openImageSource(item.url, {
        name: item.name,
        expectedFrames: item.frames,
        requireDecoder: true,
      });
      try {
        for (let i = 0; i < item.frames; i++) {
          const image = await source.decode(i);
          const { result } = predictImage(image);
          scores.push(result.score);
          labels.push(item.label);
          result.mask.dispose();
          completed++;
          setStatus(`Grid 评估 ${completed}/${total}：${item.name} 第 ${i + 1} 帧`);
          if (completed % 4 === 0) await new Promise((resolve) => setTimeout(resolve, 0));
        }
      } finally {
        source.close();
      }
    }
    const auroc = PC.metrics.rocAuc(scores, labels);
    const best = PC.metrics.bestF1Threshold(scores, labels);
    state.threshold = best.threshold;
    updateDecision();
    $('evaluation').textContent = `${total} 帧 · 图像 AUROC ${auroc.toFixed(4)} · 最佳 F1 ${best.f1.toFixed(4)} · 阈值 ${best.threshold.toFixed(5)}`;
    setStatus(`评估完成：AUROC ${auroc.toFixed(4)}，已应用最佳 F1 阈值`);
  } catch (error) {
    console.error(error);
    setStatus(`评估失败：${error.message}`);
  } finally {
    setBusy(false);
  }
}

function bindEvents() {
  $('trainGrid').addEventListener('click', () => {
    const train = state.dataset && state.dataset.train;
    if (train) trainFrom(train.url, { name: 'Grid train/good', expectedFrames: train.frames });
  });
  $('trainFile').addEventListener('change', async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    try {
      await trainFrom(file, { name: file.name });
    } finally {
      event.target.value = '';
    }
  });
  $('file').addEventListener('change', async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    try {
      await openForTesting(file, { name: file.name });
    } finally {
      event.target.value = '';
    }
  });
  $('sample').addEventListener('click', () => {
    if (!state.samples.length) return;
    const item = state.samples[Math.floor(Math.random() * state.samples.length)];
    openForTesting(item.url, { name: item.name, label: item.label });
  });
  $('run').addEventListener('click', detect);
  $('gridClass').addEventListener('change', () => {
    const item = selectedDatasetItem();
    if (item) openForTesting(item.url, {
      name: `Grid test/${item.name}`,
      label: item.label,
      expectedFrames: item.frames,
      requireDecoder: true,
    });
  });
  $('loadFrame').addEventListener('click', showSelectedFrame);
  $('frame').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') showSelectedFrame();
  });
  $('randomGrid').addEventListener('click', () => {
    const item = state.dataset.test[Math.floor(Math.random() * state.dataset.test.length)];
    $('gridClass').value = item.name;
    openForTesting(item.url, {
      name: `Grid test/${item.name}`,
      label: item.label,
      expectedFrames: item.frames,
      requireDecoder: true,
      frameIndex: Math.floor(Math.random() * item.frames),
    });
  });
  $('evaluate').addEventListener('click', evaluateGrid);
  window.addEventListener('beforeunload', () => {
    if (state.source) state.source.close();
  });
}

async function main() {
  if (new URLSearchParams(location.search).get('embed') === '1') document.body.classList.add('embed');
  bindEvents();
  setBusy(true);
  await initBackend();
  try {
    await loadModel();
    await Promise.all([loadSamples(), loadDataset()]);
    setStatus(`模型就绪：${state.model.backbone.name} · 输入 ${state.model.params.imagesize}px；可训练或直接测试`);
    postHost('patchcore-ready', {
      backend: window.tf.getBackend(),
      bank: `${state.model.bank.rows}×${state.model.bank.cols}`,
    });
  } catch (error) {
    console.error(error);
    setStatus(`初始化失败：${error.message}`);
    postHost('patchcore-error', { message: error.message });
  } finally {
    setBusy(false);
  }
}

main().catch((error) => {
  console.error(error);
  setStatus(`页面初始化失败：${error.message}`);
  setBusy(false);
});
})();
