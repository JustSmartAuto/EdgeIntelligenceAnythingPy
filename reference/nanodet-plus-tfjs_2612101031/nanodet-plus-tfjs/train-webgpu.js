// WebGPU 训练编排器：本地起服务 + Puppeteer 驱动 Chrome（无头），在浏览器内用 TF.js WebGPU 后端训练 NanoDet-Plus 检测模型
const fs = require('fs');
const path = require('path');
const http = require('http');
const process = require('process');
const puppeteer = require('puppeteer-core');
const { config, ROOT } = require('./config');
const { listSamples } = require('./src/dataset');

function argValue(name, fallback) {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx === -1 || !process.argv[idx + 1]) return fallback;
  const v = process.argv[idx + 1];
  return Number.isNaN(Number(v)) ? v : Number(v);
}

function findChrome() {
  const env = process.env.CHROME_PATH;
  const candidates = [
    env,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ].filter(Boolean);
  const found = candidates.find((p) => fs.existsSync(p));
  if (!found) throw new Error('未找到 Chrome/Edge，请设置 CHROME_PATH');
  return found;
}

function startServer(images, train, val) {
  const tfPath = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs', 'dist', 'tf.js');
  const webgpuPath = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs-backend-webgpu', 'dist', 'tf-backend-webgpu.js');
  const appPath = path.join(ROOT, 'browser', 'train-browser.js');
  const modelPath = path.join(ROOT, 'browser', 'nanodet-browser.js');
  const html = '<!doctype html><html><head><meta charset="utf-8"><title>NanoDet-Plus TF.js WebGPU 训练</title></head><body>'
    + '<script src="/tf.js"></script><script src="/tf-backend-webgpu.js"></script>'
    + '<script src="/nanodet.js"></script><script src="/app.js"></script></body></html>';

  const server = http.createServer((req, res) => {
    const url = req.url.split('?')[0];
    const rawUrl = req.url;
    res.on('finish', () => {
      if (res.statusCode >= 400) {
        console.log(new Date().toISOString(), `[server] ${req.method} ${rawUrl} -> ${res.statusCode}`);
      }
    });
    if (url === '/favicon.ico') {
      res.writeHead(204); res.end();
    } else if (url === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(html);
    } else if (url === '/tf.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript' });
      fs.createReadStream(tfPath).pipe(res);
    } else if (url === '/tf-backend-webgpu.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript' });
      fs.createReadStream(webgpuPath).pipe(res);
    } else if (url === '/nanodet.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript' });
      fs.createReadStream(modelPath).pipe(res);
    } else if (url === '/app.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript' });
      fs.createReadStream(appPath).pipe(res);
    } else if (url === '/api/samples') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ train, val }));
    } else if (url === '/api/model') {
      // 诊断用：把已导出的模型（model.json + weights.bin）以 ArrayBuffer 形式提供给浏览器
      const manifest = JSON.parse(fs.readFileSync(config.modelPath, 'utf-8'));
      const buf = fs.readFileSync(path.join(path.dirname(config.modelPath), 'weights.bin'));
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
      res.end(Buffer.concat([Buffer.from(JSON.stringify({ modelTopology: manifest.modelTopology, weightSpecs: manifest.weightSpecs })), Buffer.from([0]), Buffer.from(ab)]));
    } else if (url.startsWith('/img/')) {
      const id = Number(url.slice('/img/'.length).replace(/\.(jpe?g|png)$/i, ''));
      const sample = images[id];
      if (!sample || !fs.existsSync(sample.filePath)) { res.writeHead(404); res.end(); return; }
      res.writeHead(200, { 'Content-Type': 'image/jpeg' });
      fs.createReadStream(sample.filePath).pipe(res);
    } else {
      res.writeHead(404); res.end();
    }
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
  });
}

function saveModel(result) {
  const dir = path.dirname(config.modelPath);
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  const manifest = {
    format: result.format,
    generatedBy: result.generatedBy,
    modelTopology: result.modelTopology,
    weightSpecs: result.weightSpecs,
    userDefinedMetadata: {
      classNames: result.classNames,
      inputSize: result.inputSize,
      backend: result.backend,
      bestEpoch: result.bestEpoch,
      bestValLoss: result.bestValLoss,
    },
  };
  fs.writeFileSync(config.modelPath, JSON.stringify(manifest, null, 2));
  fs.writeFileSync(path.join(dir, 'weights.bin'), Buffer.from(result.weightsBase64, 'base64'));
}

async function main() {
  console.log(new Date().toISOString(), 'NanoDet-Plus TF.js - WebGPU 检测训练开始');
  config.epochs = argValue('epochs', config.epochs);
  config.batchSize = argValue('batch', config.batchSize);
  config.learningRate = argValue('lr', config.learningRate);

  const { train, test } = listSamples(config);
  const trainItems = train.map((s, i) => ({
    id: i, url: `/img/${i}`, stem: s.stem, boxes: s.boxes, split: 'train', filePath: s.filePath,
  }));
  const valItems = test.map((s, i) => ({
    id: trainItems.length + i, url: `/img/${trainItems.length + i}`, stem: s.stem, boxes: s.boxes,
    split: 'test', filePath: s.filePath,
  }));
  const images = [...trainItems, ...valItems];
  console.log(new Date().toISOString(), `训练集 ${trainItems.length} 张, 验证集 ${valItems.length} 张`);

  const chromePath = findChrome();
  console.log(new Date().toISOString(), 'Chrome:', chromePath);
  const { server, port } = await startServer(images, trainItems, valItems);
  let browser;
  try {
    browser = await puppeteer.launch({
      executablePath: chromePath,
      headless: 'new',
      protocolTimeout: 0,
      // 注意：不能加 --use-angle=vulkan，否则 Dawn 枚举不到适配器（返回 null）
      args: [
        '--enable-unsafe-webgpu',
        '--enable-features=WebGPU',
        '--no-sandbox',
        '--disable-dev-shm-usage',
        '--window-size=1280,900',
      ],
    });
    const page = await browser.newPage();
    page.on('console', (msg) => console.log(msg.text()));
    page.on('pageerror', (err) => console.error('[浏览器错误]', err.message));
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });

    const result = await page.evaluate((cfg) => window.runTraining(cfg), {
      inputSize: config.inputSize,
      channels: config.channels,
      epochs: config.epochs,
      batchSize: config.batchSize,
      learningRate: config.learningRate,
      weightDecay: config.weightDecay,
      warmupSteps: config.warmupSteps,
      warmupRatio: config.warmupRatio,
      gradClip: config.gradClip,
      seed: config.seed,
      augment: config.augment,
      noAugment: process.argv.includes('--no-augment'),
      clsOnlySteps: argValue('clsOnlySteps', 0),
      classNames: config.classNames,
      numClasses: config.numClasses,
      backbone: config.backbone,
      fpn: config.fpn,
      head: config.head,
      auxHead: config.auxHead,
    });
    saveModel(result);
    console.log(new Date().toISOString(), 'WebGPU 训练完成:', {
      backend: result.backend,
      bestEpoch: result.bestEpoch,
      bestValLoss: result.bestValLoss,
      modelPath: config.modelPath,
    });
  } finally {
    if (browser) await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
}

main().catch((err) => {
  console.error('WebGPU 训练失败:', err);
  process.exitCode = 1;
});
