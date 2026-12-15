// WebGPU 训练编排器：本地起服务 + Puppeteer 驱动 Chrome/Edge（无头），在浏览器内完成
// JEPA 自监督预训练 + 线性探测，并导出两个 TF.js layers 模型：
//   models/encoder/model.json     JEPA 表征模型（图像 -> patch tokens）
//   models/classifier/model.json  冻结 encoder + 线性头（MNIST 分类推理）
// 用法: node train-webgpu.js [--epochs 20] [--probe-epochs 10] [--batch 128] [--lr 0.001]
//        [--limit 2000] [--synthetic] [--data <MNIST_IDX目录>] [--sigreg 0.02] [--out-dir models]
//   --limit N    只用前 N 张训练图（冒烟测试）
//   --synthetic  强制使用合成数字数据（默认在无 MNIST IDX 时自动回退）
//   --sigreg C   叠加 SIGReg 正态性正则，系数 C（默认 0，仅靠 EMA 防坍缩）
const fs = require('fs');
const path = require('path');
const http = require('http');
const process = require('process');
const puppeteer = require('puppeteer-core');
const { config, ROOT } = require('./config');
const { loadImageSet, hasMnist } = require('./src/data');
const { loadSyntheticSet } = require('./src/synthetic');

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

function u8ToB64(u8) {
  return Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString('base64');
}

function startServer(payload) {
  // 用 require.resolve 定位 TF.js dist，兼容 NODE_PATH 指向参考工程 node_modules 的复用方式
  const tfPath = require.resolve('@tensorflow/tfjs/dist/tf.js');
  const webgpuPath = require.resolve('@tensorflow/tfjs-backend-webgpu/dist/tf-backend-webgpu.js');
  const modelPath = path.join(ROOT, 'src', 'jepa-model.js');
  const appPath = path.join(ROOT, 'browser', 'train-browser.js');
  const html = '<!doctype html><html><head><meta charset="utf-8"><title>JEPA-MNIST TF.js 训练</title></head><body>'
    + '<script src="/tf.js"></script><script src="/tf-backend-webgpu.js"></script>'
    + '<script src="/jepa-model.js"></script><script src="/app.js"></script></body></html>';

  const server = http.createServer((req, res) => {
    const url = req.url.split('?')[0];
    const js = { 'Content-Type': 'application/javascript' };
    if (url === '/favicon.ico') { res.writeHead(204); res.end(); return; }
    if (url === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(html);
    } else if (url === '/tf.js') {
      res.writeHead(200, js); fs.createReadStream(tfPath).pipe(res);
    } else if (url === '/tf-backend-webgpu.js') {
      res.writeHead(200, js); fs.createReadStream(webgpuPath).pipe(res);
    } else if (url === '/jepa-model.js') {
      res.writeHead(200, js); fs.createReadStream(modelPath).pipe(res);
    } else if (url === '/app.js') {
      res.writeHead(200, js); fs.createReadStream(appPath).pipe(res);
    } else if (url === '/api/data') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(payload));
    } else {
      res.writeHead(404); res.end();
    }
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
  });
}

function saveArtifacts(artifacts, modelPath, metadata) {
  const dir = path.dirname(modelPath);
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  const manifest = {
    format: artifacts.format,
    generatedBy: artifacts.generatedBy,
    modelTopology: artifacts.modelTopology,
    weightSpecs: artifacts.weightSpecs,
    userDefinedMetadata: metadata,
  };
  fs.writeFileSync(modelPath, JSON.stringify(manifest, null, 2));
  fs.writeFileSync(path.join(dir, 'weights.bin'), Buffer.from(artifacts.weightsBase64, 'base64'));
  return { modelPath, weightsPath: path.join(dir, 'weights.bin') };
}

async function main() {
  console.log(new Date().toISOString(), 'JEPA-MNIST TF.js - 训练开始（自监督预训练 + 线性探测）');
  const epochs = argValue('epochs', config.pretrain.epochs);
  const probeEpochs = argValue('probe-epochs', config.probe.epochs);
  const batchSize = argValue('batch', config.pretrain.batchSize);
  const learningRate = argValue('lr', config.pretrain.learningRate);
  const limit = argValue('limit', 0);
  const sigreg = argValue('sigreg', config.pretrain.sigregCoef);
  const useSynthetic = process.argv.includes('--synthetic');
  const dataDir = argValue('data', config.dataDir);
  const outDir = argValue('out-dir', path.join(ROOT, 'models'));

  // 数据源：MNIST IDX 优先，缺失时自动回退合成数字（离线冒烟）
  let data, source;
  if (!useSynthetic && hasMnist(dataDir)) {
    data = loadImageSet(dataDir, config.valSplit, config.seed);
    source = 'mnist';
  } else {
    if (!useSynthetic) console.log(new Date().toISOString(), `未在 ${dataDir} 找到 MNIST IDX，改用合成数字（可先运行 node download-data.js）`);
    data = loadSyntheticSet({ ...config.synthetic, valSplit: config.valSplit, seed: config.seed });
    source = 'synthetic';
  }
  console.log(new Date().toISOString(), `数据源=${source} train=${data.trainIdx.length} val=${data.valIdx.length} test=${data.testLabels.length}`);

  let trainIdx = data.trainIdx;
  let valIdx = data.valIdx;
  if (limit > 0) {
    trainIdx = trainIdx.slice(0, limit);
    valIdx = valIdx.slice(0, Math.max(64, Math.floor(limit / 10)));
    console.log(new Date().toISOString(), `--limit ${limit}: 仅用 train=${trainIdx.length} val=${valIdx.length}`);
  }

  const payload = {
    source,
    trainImages: u8ToB64(data.trainImages),
    trainLabels: u8ToB64(data.trainLabels),
    testImages: u8ToB64(data.testImages),
    testLabels: u8ToB64(data.testLabels),
    trainIdx,
    valIdx,
  };

  const chromePath = findChrome();
  console.log(new Date().toISOString(), 'Chrome:', chromePath);
  const { server, port } = await startServer(payload);
  let browser;
  try {
    browser = await puppeteer.launch({
      executablePath: chromePath,
      headless: 'new',
      protocolTimeout: 0,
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
      model: config.model,
      mask: config.mask,
      mean: config.mean,
      std: config.std,
      numClasses: config.numClasses,
      imgSize: config.imgSize,
      seed: config.seed,
      pretrain: {
        ...config.pretrain,
        epochs,
        batchSize,
        learningRate,
        sigregCoef: sigreg,
      },
      probe: { ...config.probe, epochs: probeEpochs },
    });

    const encPath = path.join(outDir, 'encoder', 'model.json');
    const clsPath = path.join(outDir, 'classifier', 'model.json');
    saveArtifacts(result.encoder, encPath, {
      task: 'jepa-self-supervised',
      arch: 'jepa-vit',
      source,
      backend: result.backend,
      params: result.params,
      predictorParams: result.predictorParams,
      mask: config.mask,
      pretrain: { ...config.pretrain, epochs, batchSize, learningRate, sigregCoef: sigreg },
      finalPredLoss: result.finalPredLoss,
      finalEmbStd: result.finalEmbStd,
      history: result.pretrainHistory,
    });
    saveArtifacts(result.classifier, clsPath, {
      task: 'mnist-classification',
      arch: 'jepa-linear-probe',
      source,
      backend: result.backend,
      bestEpoch: result.bestEpoch,
      bestValAcc: result.bestValAcc,
      testAcc: result.testAcc,
      probe: { ...config.probe, epochs: probeEpochs },
      history: result.probeHistory,
    });
    console.log(new Date().toISOString(), '训练完成:', {
      backend: result.backend,
      source,
      finalPredLoss: result.finalPredLoss,
      finalEmbStd: result.finalEmbStd,
      bestValAcc: (result.bestValAcc * 100).toFixed(2) + '%',
      testAcc: (result.testAcc * 100).toFixed(2) + '%',
      encoder: encPath,
      classifier: clsPath,
    });
  } finally {
    if (browser) await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
}

main().catch((err) => {
  console.error('训练失败:', err);
  process.exitCode = 1;
});
