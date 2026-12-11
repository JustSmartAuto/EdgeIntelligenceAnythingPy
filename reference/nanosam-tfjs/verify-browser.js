// 交互自动验证：Puppeteer 打开 Demo 页，模拟点提示 / 框提示 / 参考框对齐，
// 检查掩码是否随提示变化、对齐指标是否写入，并截图存档。
// 用法: node verify-browser.js [--port 8891] [--timeout 240000]
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const puppeteer = require('puppeteer-core');
const { ROOT } = require('./config');

function argValue(name, fallback) {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx === -1 || !process.argv[idx + 1]) return fallback;
  const v = process.argv[idx + 1];
  return Number.isNaN(Number(v)) ? v : Number(v);
}

function findChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ].filter(Boolean);
  const found = candidates.find((p) => fs.existsSync(p));
  if (!found) throw new Error('未找到 Chrome/Edge，请设置 CHROME_PATH');
  return found;
}

async function main() {
  const port = argValue('port', 8891);
  const timeout = argValue('timeout', 240000);
  const server = spawn(process.execPath, [path.join(ROOT, 'serve-demo.js'), '--port', String(port)], {
    stdio: 'inherit',
  });
  await new Promise((r) => setTimeout(r, 1200));

  let browser;
  let failed = false;
  try {
    browser = await puppeteer.launch({
      executablePath: findChrome(),
      headless: 'new',
      args: ['--enable-unsafe-webgpu', '--enable-features=WebGPU', '--no-sandbox',
        '--disable-dev-shm-usage', '--ignore-gpu-blocklist'],
    });
    const page = await browser.newPage();
    await page.setViewport({ width: 1280, height: 900 });
    page.on('pageerror', (e) => { console.error('[浏览器错误]', e.message); failed = true; });

    // 用 PyTorch 同一份缩放输入，避免浏览器 canvas 重采样影响数值结论
    await page.goto(`http://127.0.0.1:${port}/?refinput=1`, { waitUntil: 'load', timeout: 60000 });
    await page.waitForFunction(() => window.NanoSAMApp && window.NanoSAMApp.ready === true, {
      timeout, polling: 500,
    });
    const ready = await page.evaluate(() => window.NanoSAMApp.snapshot());
    console.log(`[verify] 就绪: 后端=${ready.backend} 参数=${ready.params.toLocaleString()} 编码=${ready.encMs.toFixed(0)}ms`);

    const box = await (await page.$('#stage-canvas')).boundingBox();
    const toPage = (x, y) => [box.x + (x / 1180) * box.width, box.y + (y / 760) * box.height];

    // 1) 单点提示（点在狗身上）
    const [px, py] = toPage(590, 380);
    await page.mouse.click(px, py);
    await page.waitForFunction(() => window.NanoSAMApp.state.last !== null, { timeout: 120000, polling: 200 });
    const pointSnap = await page.evaluate(() => window.NanoSAMApp.snapshot());
    console.log(`[verify] 点提示: scores=${pointSnap.iou.map((v) => v.toFixed(4)).join('/')} area=${pointSnap.area}`);

    // 2) 框提示（拖动）
    const [bx0, by0] = toPage(150, 120);
    const [bx1, by1] = toPage(900, 700);
    await page.mouse.move(bx0, by0);
    await page.mouse.down();
    await page.mouse.move(bx1, by1, { steps: 12 });
    await page.mouse.up();
    await page.waitForFunction(() => window.NanoSAMApp.state.prompts.box !== null, { timeout: 120000, polling: 200 });
    const boxSnap = await page.evaluate(() => window.NanoSAMApp.snapshot());
    console.log(`[verify] 框提示: scores=${boxSnap.iou.map((v) => v.toFixed(4)).join('/')} area=${boxSnap.area}`);

    // 3) 与 PyTorch 参考对齐
    await page.click('#btn-align');
    await page.waitForFunction(() => {
      const e = document.getElementById('a-iou');
      return e && e.textContent && e.textContent !== '-';
    }, { timeout: 180000, polling: 300 });
    const align = await page.evaluate(() => ({
      feat: document.getElementById('a-feat').textContent,
      featMean: document.getElementById('a-feat-mean').textContent,
      low: document.getElementById('a-low').textContent,
      scores: document.getElementById('a-scores').textContent,
      iou: document.getElementById('a-iou').textContent,
    }));
    console.log(`[verify] 对齐: 特征 max|Δ|=${align.feat} mean|Δ|=${align.featMean} lowRes max|Δ|=${align.low}`);
    console.log(`[verify] 对齐: 得分Δ=${align.scores} 掩码 IoU=${align.iou}`);

    const iouMin = Math.min(...align.iou.split('/').map((v) => parseFloat(v)));
    if (!(iouMin > 0.9)) {
      console.error(`[verify] 失败: 掩码 IoU 过低 ${align.iou}`);
      failed = true;
    }
    if (pointSnap.area === 0 || boxSnap.area === 0) {
      console.error('[verify] 失败: 提示没有产生掩码');
      failed = true;
    }

    const shot = path.join(ROOT, 'outputs', 'verify-demo.png');
    fs.mkdirSync(path.dirname(shot), { recursive: true });
    await page.screenshot({ path: shot, fullPage: true });
    console.log(`[verify] 截图: ${shot}`);
  } catch (e) {
    console.error('[verify] 失败:', e.message);
    failed = true;
  } finally {
    if (browser) await browser.close();
    server.kill();
  }
  process.exitCode = failed ? 1 : 0;
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
