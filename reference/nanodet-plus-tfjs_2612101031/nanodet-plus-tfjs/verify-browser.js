// 验证：浏览器端加载导出的 model.json + weights.bin 并推理（与训练同款 WebGPU 环境）
const fs = require('fs');
const path = require('path');
const http = require('http');
const puppeteer = require('puppeteer-core');

function findChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ].filter(Boolean);
  return candidates.find((p) => fs.existsSync(p));
}

const ROOT = __dirname;
const imgPath = 'E:/捷思/开发/NanoDet迷你定位_2612072007/2806-P1_TopCam2部件定位_2612081209_20261208_181822/split/yolo/images/test/img_00001.jpg';
const modelJson = fs.readFileSync(path.join(ROOT, 'models', 'model.json'), 'utf8');
const weightsB64 = fs.readFileSync(path.join(ROOT, 'models', 'weights.bin')).toString('base64');

const PAGE = `<!doctype html><meta charset="utf-8"><body>
<script src="/tf.js"></script>
<script src="/tf-backend-webgpu.js"></script>
<script src="/nanodet.js"></script>
<script src="/inject.js"></script>
<script>
window.runVerify = async function (imgUrl) {
  const out = [];
  await tf.setBackend('webgpu');
  await tf.ready();
  out.push('backend=' + tf.getBackend());
  const wbytes = atob(window.WEIGHTS_B64);
  const wbuf = new ArrayBuffer(wbytes.length);
  const wview = new Uint8Array(wbuf);
  for (let i = 0; i < wbytes.length; i++) wview[i] = wbytes.charCodeAt(i);
  const handler = tf.io.fromMemory({
    modelTopology: window.MODEL_JSON.modelTopology,
    weightSpecs: window.MODEL_JSON.weightSpecs,
    weightData: wbuf,
    format: window.MODEL_JSON.format,
    generatedBy: window.MODEL_JSON.generatedBy,
    userDefinedMetadata: window.MODEL_JSON.userDefinedMetadata,
  });
  const model = await tf.loadLayersModel(handler);
  out.push('model outputs=' + model.outputs.length + ' layers=' + model.layers.length);
  const blob = await (await fetch(imgUrl)).blob();
  const bmp = await createImageBitmap(blob);
  const size = window.MODEL_JSON.userDefinedMetadata.inputSize;
  const canvas = document.createElement('canvas');
  canvas.width = size; canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, size, size);
  const rgba = ctx.getImageData(0, 0, size, size).data;
  const rgb = new Float32Array(size * size * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = (rgba[i]-128)/128; rgb[j+1] = (rgba[i+1]-128)/128; rgb[j+2] = (rgba[i+2]-128)/128; }
  const x = tf.tensor4d(rgb, [1, size, size, 3]);
  const p = model.predict(x);
  const arr = Array.isArray(p) ? p[0] : p;
  out.push('pred shape=' + arr.shape.join('x'));
  const N = 3598;
  const main = arr.rank === 3 ? arr.slice([0,0,0],[1,N,36]).reshape([N,36]) : arr;
  const cls = tf.sigmoid(main.slice([0,0],[N,4])).arraySync();
  const flat = cls.flat();
  out.push('sigmoid max=' + Math.max(...flat).toFixed(4) + ' avg=' + (flat.reduce((a,b)=>a+b,0)/flat.length).toFixed(4));
  for (let c = 0; c < 4; c++) {
    let best = -1, bi = -1;
    for (let i = 0; i < N; i++) { if (cls[i][c] > best) { best = cls[i][c]; bi = i; } }
    out.push('class' + c + ' best=' + best.toFixed(4));
  }
  return out.join('\\n');
};
</script></body>`;

(async () => {
  const chrome = findChrome();
  const server = http.createServer((req, res) => {
    const u = req.url.split('?')[0];
    if (u === '/') { res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(PAGE); }
    else if (u === '/inject.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript' });
      res.end('window.MODEL_JSON = ' + modelJson + ';\nwindow.WEIGHTS_B64 = "' + weightsB64 + '";\n');
    }
    else if (u === '/img.jpg') { res.writeHead(200, { 'Content-Type': 'image/jpeg' }); fs.createReadStream(imgPath).pipe(res); }
    else if (u === '/tf.js') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs', 'dist', 'tf.js')).pipe(res); }
    else if (u === '/tf-backend-webgpu.js') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs-backend-webgpu', 'dist', 'tf-backend-webgpu.js')).pipe(res); }
    else if (u === '/nanodet.js') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(path.join(ROOT, 'browser', 'nanodet-browser.js')).pipe(res); }
    else { res.writeHead(404); res.end(); }
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;

  const browser = await puppeteer.launch({
    executablePath: chrome, headless: 'new', protocolTimeout: 0,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--enable-unsafe-webgpu', '--enable-features=WebGPU'],
  });
  const page = await browser.newPage();
  page.on('console', (m) => console.log('[console]', m.text()));
  page.on('pageerror', (e) => console.log('[pageerror]', e.message));
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });
  const result = await page.evaluate(async (base) => window.runVerify(base + '/img.jpg'),
    `http://127.0.0.1:${port}`).catch((e) => 'ERR ' + e.message);
  console.log('=== 浏览器端推理结果 ===');
  console.log(result);
  await browser.close();
  await new Promise((r) => server.close(r));
})();
