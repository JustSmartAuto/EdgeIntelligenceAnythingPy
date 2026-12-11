// Node 编排推理：启动 Demo 服务 + Puppeteer 无头 Chrome，在浏览器内用 WebGPU 跑完
// 预处理 -> TinyViT 编码 -> 提示解码，并与 PyTorch 参考输出逐项对齐。
// 说明：1024x1024 的 TinyViT 在纯 Node CPU 上会慢到不可用，因此推理固定在浏览器后端执行。
// 用法: node predict.js [--port 8892] [--timeout 240000] [--no-shot]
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

function hasFlag(name) {
  return process.argv.includes(`--${name}`);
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
  const port = argValue('port', 8892);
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
    page.on('console', (m) => {
      const t = m.text();
      if (t.startsWith('[nanosam]')) console.log(t);
      else if (m.type() === 'error') console.warn('[console]', t);
    });
    page.on('pageerror', (e) => { console.error('[浏览器错误]', e.stack || e.message); failed = true; });

    console.log(`[predict] 打开 http://127.0.0.1:${port}/?autorun=1`);
    const query = hasFlag('stagedebug') ? '?autorun=1&stagedebug=1' : '?autorun=1';
    await page.goto(`http://127.0.0.1:${port}/${query}`, { waitUntil: 'load', timeout: 60000 });
    await page.waitForFunction(() => window.__nanosamSummary !== undefined, { timeout, polling: 500 });

    const s = await page.evaluate(() => window.__nanosamSummary);
    console.log('\n=== 推理结果（浏览器 WebGPU） ===');
    console.log(`  后端          : ${s.backend}`);
    console.log(`  参数量        : ${s.params.toLocaleString()}`);
    console.log(`  编码耗时      : ${s.encMs.toFixed(0)} ms`);
    console.log(`  解码耗时      : ${s.decMs.toFixed(0)} ms`);
    if (s.iou) console.log(`  mask 得分     : ${s.iou.map((v) => v.toFixed(4)).join(' / ')}`);
    if (s.area) console.log(`  前景像素      : ${s.area}`);

    console.log('\n=== 与 PyTorch 参考对齐 ===');
    console.log(`  特征图 max|Δ| : ${s.maxDiff.toExponential(3)}`);
    console.log(`  特征图 mean|Δ|: ${s.meanDiff.toExponential(3)}`);
    console.log(`  low-res max|Δ|: ${s.lowDiff === null ? '-' : s.lowDiff.toFixed(5)}`);
    console.log(`  解码器隔离    : ${s.decoderDiff === null ? '-' : s.decoderDiff.toFixed(5)}`
      + `（输入 PyTorch 特征时的 low-res 偏差）`);
    console.log(`  得分 Δ        : ${s.scoreDiff.map((v) => v.toFixed(5)).join(' / ')}`);
    console.log(`  掩码 IoU      : ${s.ious.map((v) => v.toFixed(4)).join(' / ')}`);

    const stageDiffs = await page.evaluate(() => window.__nanosamStageDiffs || null);
    if (stageDiffs) {
      console.log('\n=== 逐阶段对比（仅 --stagedebug） ===');
      for (const [name, d] of Object.entries(stageDiffs)) {
        console.log(`  ${name.padEnd(13)} max|Δ|=${d.error ? d.error : d.max.toExponential(3)}`
          + ` mean|Δ|=${d.error ? '-' : d.mean.toExponential(3)}`);
      }
    }
    const winDiffs = await page.evaluate(() => window.__nanosamWindowDiffs || null);
    if (winDiffs) {
      console.log('=== 单窗口算子对比 ===');
      for (const [name, d] of Object.entries(winDiffs)) {
        console.log(`  ${name.padEnd(8)} max|Δ|=${d.error ? d.error : d.max.toExponential(3)}`
          + ` mean|Δ|=${d.error ? '-' : d.mean.toExponential(3)}`);
      }
    }

    const iouMin = Math.min(...s.ious);
    if (iouMin < 0.9) {
      console.warn(`[predict] 警告: 最小掩码 IoU ${iouMin.toFixed(4)} 偏低（检查数值对齐）`);
      failed = true;
    }

    if (!hasFlag('no-shot')) {
      const shot = path.join(ROOT, 'outputs', 'predict-demo.png');
      fs.mkdirSync(path.dirname(shot), { recursive: true });
      await page.screenshot({ path: shot, fullPage: true });
      console.log(`\n[predict] 截图: ${shot}`);
    }
  } catch (e) {
    console.error('[predict] 失败:', e.message);
    failed = true;
  } finally {
    if (browser) await browser.close();
    server.kill();
  }
  process.exitCode = failed ? 1 : 0;
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
