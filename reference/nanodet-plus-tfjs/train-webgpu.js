// WebGPU 训练编排器：本地起服务 + Puppeteer 驱动 Chrome，在浏览器内用 TF.js WebGPU 后端训练
const fs = require('fs');
const path = require('path');
const http = require('http');
const process = require('process');
const puppeteer = require('puppeteer-core');
const { config, ROOT } = require('./config');
const { listSamples, splitSamples } = require('./src/dataset');

function argValue(name, fallback) {
  const idx = process.argv.indexOf(`--${name}`);
  return idx !== -1 && process.argv[idx + 1] ? Number(process.argv[idx + 1]) : fallback;
}

function findChrome() {
  const env = process.env.CHROME_PATH;
  const candidates = [
    env,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ].filter(Boolean);
  const found = candidates.find((p) => fs.existsSync(p));
  if (!found) throw new Error('未找到 Chrome/Edge，请设置 CHROME_PATH');
  return found;
}

function startServer(samples, train, val) {
  const tfPath = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs', 'dist', 'tf.js');
  const webgpuPath = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs-backend-webgpu', 'dist', 'tf-backend-webgpu.js');
  const appPath = path.join(ROOT, 'browser', 'train-browser.js');
  const html = '<!doctype html><html><head><meta charset="utf-8"><title>NanoDet TF.js WebGPU 训练</title></head><body>'
    + '<script src="/tf.js"></script><script src="/tf-backend-webgpu.js"></script><script src="/app.js"></script></body></html>';

  const server = http.createServer((req, res) => {
    const url = req.url.split('?')[0];
    if (url === '/favicon.ico') {
      res.writeHead(204);
      res.end();
    } else if (url === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(html);
    } else if (url === '/tf.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript' });
      fs.createReadStream(tfPath).pipe(res);
    } else if (url === '/tf-backend-webgpu.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript' });
      fs.createReadStream(webgpuPath).pipe(res);
    } else if (url === '/app.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript' });
      fs.createReadStream(appPath).pipe(res);
    } else if (url === '/api/samples') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ train, val }));
    } else if (url.startsWith('/img/')) {
      const id = Number(url.slice('/img/'.length));
      const sample = samples[id];
      if (!sample || !fs.existsSync(sample.filePath)) {
        res.writeHead(404);
        res.end();
        return;
      }
      res.writeHead(200, { 'Content-Type': 'image/jpeg' });
      fs.createReadStream(sample.filePath).pipe(res);
    } else {
      res.writeHead(404);
      res.end();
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
    userDefinedMetadata: { classNames: config.classNames, backend: 'webgpu' },
  };
  fs.writeFileSync(config.modelPath, JSON.stringify(manifest, null, 2));
  fs.writeFileSync(path.join(dir, 'weights.bin'), Buffer.from(result.weightsBase64, 'base64'));
}

async function main() {
  console.log(new Date().toISOString(), 'NanoDet-Plus TF.js - WebGPU 训练开始');
  config.epochs = argValue('epochs', config.epochs);
  config.batchSize = argValue('batch', config.batchSize);

  const all = listSamples(config).map((s, i) => ({ ...s, id: i, url: `/img/${i}` }));
  const { train, val } = splitSamples(all, config.validationSplit, config.seed);
  console.log(new Date().toISOString(), '样本总数:', all.length, '训练集:', train.length, '验证集:', val.length);

  const chromePath = findChrome();
  console.log(new Date().toISOString(), 'Chrome:', chromePath);
  const { server, port } = await startServer(all, train, val);
  let browser;
  try {
    browser = await puppeteer.launch({
      executablePath: chromePath,
      headless: false,
      protocolTimeout: 0,
      args: [
        '--enable-unsafe-webgpu',
        '--enable-features=Vulkan',
        '--no-sandbox',
        '--disable-dev-shm-usage',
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
      seed: config.seed,
      augment: config.augment,
      classNames: config.classNames,
    });
    saveModel(result);
    console.log(new Date().toISOString(), 'WebGPU 训练完成:', {
      backend: result.backend,
      bestEpoch: result.bestEpoch,
      bestValLoss: result.bestValLoss,
      bestValAccuracy: result.bestValAccuracy,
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
