// 完整损失下的分类收敛对比：shared / split / split_lowbias，并打印损失分项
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
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ].filter(Boolean);
  return candidates.find((p) => fs.existsSync(p));
}

(async () => {
  const { train } = listSamples(config);
  const imgPath = train[0].filePath;
  const tfPath = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs', 'dist', 'tf.js');
  const webgpuPath = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs-backend-webgpu', 'dist', 'tf-backend-webgpu.js');
  const modelPath = path.join(ROOT, 'browser', 'nanodet-browser.js');
  const html = fs.readFileSync(path.join(ROOT, 'diag-lossmix.html'), 'utf-8');

  const server = http.createServer((req, res) => {
    const url = req.url.split('?')[0];
    if (url === '/') { res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(html); }
    else if (url === '/tf.js') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(tfPath).pipe(res); }
    else if (url === '/tf-backend-webgpu.js') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(webgpuPath).pipe(res); }
    else if (url === '/nanodet.js') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(modelPath).pipe(res); }
    else if (url === '/img/0') { res.writeHead(200, { 'Content-Type': 'image/jpeg' }); fs.createReadStream(imgPath).pipe(res); }
    else { res.writeHead(404); res.end(); }
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;

  const browser = await puppeteer.launch({
    executablePath: findChrome(),
    headless: 'new', protocolTimeout: 0,
    args: ['--enable-unsafe-webgpu', '--enable-features=WebGPU', '--no-sandbox', '--disable-dev-shm-usage'],
  });
  const page = await browser.newPage();
  page.on('console', (m) => console.log('[page]', m.text()));
  page.on('pageerror', (e) => console.error('[pageerror]', e.message));
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });

  const gts0 = train[0].boxes.map((b) => ({ label: b.label, cx: b.cx, cy: b.cy, w: b.w, h: b.h }));
  await page.evaluate((g) => { window.__gts0 = g; }, gts0);

  const cfg = {
    inputSize: config.inputSize, channels: config.channels, numClasses: config.numClasses,
    backbone: config.backbone, fpn: config.fpn, head: config.head, auxHead: config.auxHead,
  };
  const variants = process.argv.slice(2);
  const list = variants.length ? variants : ['shared', 'split', 'split_lowbias'];
  for (const v of list) {
    try {
      const r = await page.evaluate(async (c, variant, steps) => window.runLossMix(c, variant, steps, 1.0), cfg, v, 40);
      console.log(`\n=== variant=${v} numPos=${r.numPos} ===`);
      for (const row of r.log) {
        if (row.pos !== undefined) console.log(`  step${row.step}: GT=${row.pos} 背景=${row.bg}`);
        else console.log(`  step${row.step}: qfl=${row.qfl} bbox=${row.bbox} dfl=${row.dfl}`);
      }
    } catch (e) {
      console.log(`variant=${v} 失败: ${e.message}`);
    }
  }
  await browser.close();
  await new Promise((r) => server.close(r));
})().catch((e) => { console.error(e); process.exitCode = 1; });
