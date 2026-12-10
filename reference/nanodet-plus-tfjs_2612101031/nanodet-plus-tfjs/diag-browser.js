// 浏览器端诊断：加载已导出模型，对比不同图片的推理输出是否与输入相关
const fs = require('fs');
const path = require('path');
const http = require('http');
const puppeteer = require('puppeteer-core');
const { config, ROOT } = require('./config');
const { listSamples } = require('./src/dataset');

function findChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ].filter(Boolean);
  return candidates.find((p) => fs.existsSync(p));
}

function startServer(images) {
  const tfPath = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs', 'dist', 'tf.js');
  const webgpuPath = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs-backend-webgpu', 'dist', 'tf-backend-webgpu.js');
  const modelPath = path.join(ROOT, 'browser', 'nanodet-browser.js');
  const html = '<!doctype html><html><head><meta charset="utf-8"><title>diag</title></head><body>'
    + '<script src="/tf.js"></script><script src="/tf-backend-webgpu.js"></script>'
    + '<script src="/nanodet.js"></script></body></html>';
  const server = http.createServer((req, res) => {
    const url = req.url.split('?')[0];
    if (url === '/favicon.ico') { res.writeHead(204); res.end(); }
    else if (url === '/') { res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(html); }
    else if (url === '/tf.js') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(tfPath).pipe(res); }
    else if (url === '/tf-backend-webgpu.js') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(webgpuPath).pipe(res); }
    else if (url === '/nanodet.js') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(modelPath).pipe(res); }
    else if (url === '/api/model') {
      const manifest = JSON.parse(fs.readFileSync(config.modelPath, 'utf-8'));
      const buf = fs.readFileSync(path.join(path.dirname(config.modelPath), 'weights.bin'));
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
      res.end(Buffer.concat([Buffer.from(JSON.stringify({ modelTopology: manifest.modelTopology, weightSpecs: manifest.weightSpecs })), Buffer.from([0]), Buffer.from(ab)]));
    } else if (url.startsWith('/img/')) {
      const id = Number(url.slice('/img/'.length));
      const s = images[id];
      if (!s || !fs.existsSync(s.filePath)) { res.writeHead(404); res.end(); return; }
      res.writeHead(200, { 'Content-Type': 'image/jpeg' });
      fs.createReadStream(s.filePath).pipe(res);
    } else { res.writeHead(404); res.end(); }
  });
  return new Promise((r) => server.listen(0, '127.0.0.1', () => r({ server, port: server.address().port })));
}

(async () => {
  const { train } = listSamples(config);
  const images = train.map((s, i) => ({ id: i, filePath: s.filePath }));
  const chromePath = findChrome();
  const { server, port } = await startServer(images);
  const browser = await puppeteer.launch({
    executablePath: chromePath, headless: 'new', protocolTimeout: 0,
    args: ['--enable-unsafe-webgpu', '--enable-features=WebGPU', '--no-sandbox', '--disable-dev-shm-usage'],
  });
  try {
    const page = await browser.newPage();
    page.on('console', (m) => console.log('[browser]', m.text()));
    page.on('pageerror', (e) => console.error('[pageerror]', e.message));
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });
    const result = await page.evaluate(async () => {
      await tf.setBackend('webgpu'); await tf.ready();
      const raw = await (await fetch('/api/model')).arrayBuffer();
      const sep = new Uint8Array(raw).indexOf(0);
      const header = JSON.parse(new TextDecoder().decode(new Uint8Array(raw).slice(0, sep)));
      const weightData = new Uint8Array(raw).slice(sep + 1);
      const model = await tf.loadLayersModel(tf.io.fromMemory({
        modelTopology: header.modelTopology, weightSpecs: header.weightSpecs, weightData,
      }));
      const loadImg = async (url) => {
        const resp = await fetch(url); const blob = await resp.blob();
        const bmp = await createImageBitmap(blob);
        const c = document.createElement('canvas'); c.width = 416; c.height = 416;
        const ctx = c.getContext('2d', { willReadFrequently: true }); ctx.drawImage(bmp, 0, 0, 416, 416);
        const rgba = ctx.getImageData(0, 0, 416, 416).data;
        const rgb = new Float32Array(416 * 416 * 3);
        for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = (rgba[i] - 128) / 128; rgb[j + 1] = (rgba[i + 1] - 128) / 128; rgb[j + 2] = (rgba[i + 2] - 128) / 128; }
        return rgb;
      };
      const out = [];
      for (const url of ['/img/0', '/img/1']) {
        const rgb = await loadImg(url);
        const xt = tf.tensor4d(rgb, [1, 416, 416, 3]);
        const p = model.predict(xt);
        const arr = Array.isArray(p) ? p[0] : p;
        const a = await arr.array();
        let sum = 0; for (let i = 0; i < a[0].length; i++) for (let j = 0; j < 4; j++) sum += a[0][i][j];
        // 也取前 4 个输出
        const head = a[0].slice(0, 2).map((r) => r.slice(0, 4));
        out.push({ sum, head });
        xt.dispose();
      }
      return { backend: tf.getBackend(), out };
    });
    console.log('backend=', result.backend);
    for (let i = 0; i < result.out.length; i++) {
      console.log(`图${i}: 输出和=${result.out[i].sum.toFixed(3)} 前4=${JSON.stringify(result.out[i].head)}`);
    }
    const diff = Math.abs(result.out[0].sum - result.out[1].sum);
    console.log(`两图输出和差=${diff.toFixed(4)}`);
  } finally {
    await browser.close();
    await new Promise((r) => server.close(r));
  }
})().catch((e) => { console.error('诊断失败:', e); process.exitCode = 1; });
