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

function setBusy(busy) {
  state.busy = busy;
  $('trainGrid').disabled = busy || !state.pc || !state.dataset;
  $('trainFile').disabled = busy || !state.pc;
  $('coreset').disabled = busy || !state.pc;
  $('trainLimit').disabled = busy || !state.pc;
  $('file').disabled = busy || !state.pc;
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
  const modelResponse = await fetch('/model/model.json');
  if (!modelResponse.ok) throw new Error('缺少 model.json');
  const model = await modelResponse.json();
  const store = await PC.weights.loadFromUrl('/backbone');
  const pc = new PC.PatchCore(store, model.params);
  const bankResponse = await fetch('/model/bank.bin');
  if (!bankResponse.ok) throw new Error('缺少 bank.bin');
  const bankBuf = await bankResponse.arrayBuffer();
  pc.setBank(window.tf.tensor2d(new Float32Array(bankBuf), [model.bank.rows, model.bank.cols]));
  state.store = store;
  state.pc = pc;
  state.model = model;
  $('bank').textContent = `${model.bank.rows}×${model.bank.cols}`;
}

async function loadSamples() {
  try {
    const res = await fetch('/samples.json');
    if (res.ok) state.samples = await res.json();
  } catch (e) {
    state.samples = [];
  }
}

async function loadDataset() {
  const res = await fetch('/dataset/grid.json');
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

function predictImage(image) {
  const { resize, imagesize } = state.model.params;
  const pre = PC.image.preprocess(image, resize, imagesize);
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
  let embeddings = [];
  try {
    source = await openImageSource(input, Object.assign({}, options, { requireDecoder: true }));
    const ratio = Number($('coreset').value);
    if (!(ratio > 0 && ratio <= 1)) throw new Error('Coreset 比例必须在 0 到 1 之间');
    const requestedLimit = Math.max(1, Number($('trainLimit').value) || source.frameCount);
    const frameCount = Math.min(source.frameCount, requestedLimit);
    const params = Object.assign({}, state.model.params, {
      sampler: Object.assign({}, state.model.params.sampler, { percentage: ratio }),
    });
    candidate = new PC.PatchCore(state.store, params);
    let patches = 0;

    for (let i = 0; i < frameCount; i++) {
      setStatus(`提取正常特征 ${i + 1}/${frameCount}：${source.name}`);
      const image = await source.decode(i);
      const pre = PC.image.preprocess(image, params.resize, params.imagesize);
      const tensor = PC.image.toTensor(pre);
      let embedded;
      try {
        embedded = candidate.embed(tensor);
      } finally {
        tensor.dispose();
      }
      embeddings.push(embedded.features);
      patches += embedded.features.shape[0];
      if ((i + 1) % 5 === 0 || i + 1 === frameCount) {
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }

    setStatus(`Coreset 建库中：${patches} 个 patch…`);
    const all = window.tf.concat(embeddings, 0);
    embeddings.forEach((features) => features.dispose());
    embeddings = [];
    let bank;
    try {
      bank = PC.sampler.run(params.sampler.method, all, params.sampler);
    } finally {
      all.dispose();
    }
    candidate.setBank(bank);

    if (state.pc.bank) state.pc.bank.dispose();
    state.pc = candidate;
    adopted = true;
    state.model = Object.assign({}, state.model, {
      params,
      bank: { file: 'bank.bin', rows: bank.shape[0], cols: bank.shape[1] },
      stats: { trainImages: frameCount, patches, bankSize: bank.shape[0] },
    });
    state.threshold = NaN;
    state.lastScore = null;
    $('bank').textContent = `${bank.shape[0]}×${bank.shape[1]}`;
    $('score').textContent = '-';
    $('decision').textContent = '-';
    $('evaluation').textContent = 'memory bank 已更新；重新运行全量评估可获得新指标';
    $('heat').getContext('2d').clearRect(0, 0, $('heat').width, $('heat').height);
    setStatus(`训练完成：${frameCount} 帧 · ${patches} patches · bank ${bank.shape[0]}×${bank.shape[1]}`);
  } catch (error) {
    console.error(error);
    setStatus(`训练失败：${error.message}`);
  } finally {
    if (source) source.close();
    embeddings.forEach((features) => features.dispose());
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
  bindEvents();
  setBusy(true);
  await initBackend();
  try {
    await loadModel();
    await Promise.all([loadSamples(), loadDataset()]);
    setStatus(`模型就绪：${state.model.backbone.name} · 输入 ${state.model.params.imagesize}px；可训练或直接测试`);
  } catch (error) {
    console.error(error);
    setStatus(`初始化失败：${error.message}`);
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
