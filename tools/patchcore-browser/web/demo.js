// 浏览器端演示：加载 /model 下的 PatchCore 模型，交互式跑推理。
// 复用 src/*.js 的同一套实现（UMD），因此分数与 Node CLI 一致。
(function () {
'use strict';
const PC = window.PatchCore;

const $ = (id) => document.getElementById(id);
const state = { pc: null, model: null, image: null, samples: [], busy: false };

function setStatus(text) {
  $('status').textContent = text || '';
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

function imageElementToRGB(img) {
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth || img.width;
  canvas.height = img.naturalHeight || img.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const rgb = new Uint8Array(canvas.width * canvas.height * 3);
  for (let i = 0; i < canvas.width * canvas.height; i++) {
    rgb[i * 3] = data[i * 4];
    rgb[i * 3 + 1] = data[i * 4 + 1];
    rgb[i * 3 + 2] = data[i * 4 + 2];
  }
  return { width: canvas.width, height: canvas.height, data: rgb };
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
  const model = await (await fetch('/model/model.json')).json();
  const store = await PC.weights.loadFromUrl('/backbone');
  const pc = new PC.PatchCore(store, model.params);
  const bankBuf = await (await fetch('/model/bank.bin')).arrayBuffer();
  const bank = new Float32Array(bankBuf);
  pc.setBank(window.tf.tensor2d(bank, [model.bank.rows, model.bank.cols]));
  state.pc = pc;
  state.model = model;
  $('bank').textContent = `${model.bank.rows}×${model.bank.cols}`;
  setStatus(`模型就绪：${model.backbone.name} · 输入 ${model.params.imagesize}px`);
}

async function loadSamples() {
  try {
    const res = await fetch('/samples.json');
    if (!res.ok) return;
    state.samples = await res.json();
    $('sample').disabled = state.samples.length === 0;
  } catch (e) {
    /* 没有样例目录时忽略 */
  }
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

async function detect() {
  if (!state.pc || !state.image || state.busy) return;
  state.busy = true;
  $('run').disabled = true;
  setStatus('推理中…');
  const t0 = performance.now();
  try {
    const { resize, imagesize } = state.model.params;
    const pre = PC.image.preprocess(state.image, resize, imagesize);
    const tensor = PC.image.toTensor(pre);
    const r = state.pc.predict(tensor);
    tensor.dispose();
    const mask = r.mask.reshape([imagesize, imagesize]).dataSync();
    r.mask.dispose();
    drawRGB($('input'), pre.width, pre.height, pre.data);
    drawRGB($('heat'), pre.width, pre.height, PC.image.overlayHeatmap(pre, mask));
    $('score').textContent = r.score.toFixed(5);
    $('score').classList.add('hot');
    $('grid').textContent = `${r.grid[0]}×${r.grid[1]}`;
    $('elapsed').textContent = `${(performance.now() - t0).toFixed(0)} ms`;
    setStatus('完成');
  } catch (e) {
    console.error(e);
    setStatus(`推理失败: ${e.message}`);
  } finally {
    state.busy = false;
    $('run').disabled = false;
  }
}

async function main() {
  await initBackend();
  try {
    await loadModel();
    await loadSamples();
    $('file').disabled = false;
    $('run').disabled = false;
  } catch (e) {
    console.error(e);
    setStatus(`模型加载失败: ${e.message}（先运行 train.js 生成 outputs/models/<class>）`);
  }

  $('file').addEventListener('change', async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImageElement(url);
      state.image = imageElementToRGB(img);
      drawRGB($('input'), state.image.width, state.image.height, state.image.data);
      $('heat').getContext('2d').clearRect(0, 0, $('heat').width, $('heat').height);
      $('score').textContent = '-';
      await detect();
    } finally {
      URL.revokeObjectURL(url);
    }
  });

  $('sample').addEventListener('click', async () => {
    if (!state.samples.length) return;
    const item = state.samples[Math.floor(Math.random() * state.samples.length)];
    const img = await loadImageElement(item.url);
    state.image = imageElementToRGB(img);
    setStatus(`${item.label ? '缺陷' : '正常'}样例：${item.url}`);
    await detect();
  });

  $('run').addEventListener('click', detect);
}

main();
})();
