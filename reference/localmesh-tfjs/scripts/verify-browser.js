const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');
const { createStaticServer } = require('./serve.js');

function findChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe'
  ].filter(Boolean);
  const found = candidates.find(p => fs.existsSync(p));
  if (!found) throw new Error('Chrome/Edge not found');
  return found;
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function main() {
  const root = path.resolve(__dirname, '..');
  const port = 5187, debugPort = 9337;
  const server = createStaticServer(root);
  await new Promise(r => server.listen(port, '127.0.0.1', r));
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'localmesh-chrome-'));
  const chrome = spawn(findChrome(), [
    '--headless=new', '--no-sandbox', '--disable-dev-shm-usage', '--no-first-run', '--no-default-browser-check',
    '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-certificate-errors',
    `--user-data-dir=${profile}`, `--remote-debugging-port=${debugPort}`, '--window-size=1600,1180', 'about:blank'
  ], { stdio: 'ignore' });

  let ws, seq = 0;
  const pending = new Map();
  const errors = [];
  const cleanup = () => { try { if (ws) ws.close(); } catch (e) {} try { chrome.kill('SIGKILL'); } catch (e) {} try { server.close(); } catch (e) {} try { fs.rmSync(profile, { recursive: true, force: true }); } catch (e) {} };
  process.on('SIGINT', () => { cleanup(); process.exit(1); });

  try {
    let targets = null;
    for (let i = 0; i < 60; i++) {
      try { targets = await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json(); if (targets.length) break; } catch (e) {}
      await sleep(500);
    }
    if (!targets || !targets.length) throw new Error('Chrome CDP did not start');
    const page = targets.find(t => t.type === 'page') || targets[0];
    ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
    ws.onmessage = ev => {
      const msg = JSON.parse(ev.data);
      if (msg.id && pending.has(msg.id)) { const p = pending.get(msg.id); pending.delete(msg.id); msg.error ? p.reject(new Error(JSON.stringify(msg.error))) : p.resolve(msg.result); }
      else if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.text + ' ' + (msg.params.exceptionDetails.exception ? msg.params.exceptionDetails.exception.description : ''));
      else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') errors.push('console.error: ' + msg.params.args.map(a => a.value || a.description || '').join(' '));
    };
    const send = (method, params = {}) => new Promise((resolve, reject) => { const id = ++seq; pending.set(id, { resolve, reject }); ws.send(JSON.stringify({ id, method, params })); });
    const evalJs = async (expression, awaitPromise = false) => {
      const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise });
      if (r.exceptionDetails) throw new Error('Page eval failed: ' + JSON.stringify(r.exceptionDetails));
      return r.result.value;
    };

    await send('Runtime.enable'); await send('Page.enable');
    const wantBackend = process.argv.includes('--cpu') ? 'cpu' : 'webgl';
    await send('Page.navigate', { url: `http://127.0.0.1:${port}/?backend=${wantBackend}` });
    let ready = false;
    for (let i = 0; i < 180; i++) {
      ready = await evalJs(`document.body.dataset.ready === 'true'`).catch(() => false);
      if (ready) break;
      await sleep(500);
    }
    if (!ready) throw new Error('Initial browser match timed out. Page errors: ' + errors.join(' | '));
    const first = await evalJs('window.__lastResult');
    console.log('Initial match:', JSON.stringify(first));
    if (first.count !== 3) throw new Error('Expected 3 targets on initial preset');

    await evalJs(`(() => { document.querySelectorAll('#targetButtons button')[1].click(); return true; })()`);
    const rectW = await evalJs(`document.getElementById('rectCanvas').width`);
    if (!rectW) throw new Error('Rectified canvas empty after switching target');

    await evalJs(`(() => { document.getElementById('wrinkleAmp').value = 14; document.getElementById('ampVal').textContent = 14; return window.__app.runWrinkleExperiment(); })()`, true);
    const wrinkle = await evalJs('window.__app.state.lastWrinkle');
    console.log('Wrinkle experiment:', JSON.stringify(wrinkle));
    if (!wrinkle || !Number.isFinite(wrinkle.meanMesh)) { console.log('debug DOM:', await evalJs(`JSON.stringify({log:document.getElementById('log').textContent,sum:document.getElementById('wrinkleSummary').textContent,done:document.getElementById('btnWrinkle').dataset.done})`)); throw new Error('Wrinkle experiment failed'); }

    const tB = await evalJs('tf.memory().numTensors');
    await evalJs('window.__app.runMatch()', true);
    const tA = await evalJs('tf.memory().numTensors');
    console.log('Tensor count before/after repeated runMatch:', tB, tA);

    if (!process.argv.includes('--skip-bench')) {
      await evalJs('window.__app.runBenchmark()', true);
      const bench = await evalJs('window.__benchSummary');
      console.log('Browser 10-image benchmark:', JSON.stringify(bench));
      if (bench.hits < 28) throw new Error('Browser benchmark recall too low: ' + JSON.stringify(bench));
    }

    await evalJs(`(() => { document.getElementById('preset').value = 0; document.querySelector('#preset').onchange(); return true; })()`);
    for (let i = 0; i < 60; i++) { await sleep(300); if (await evalJs(`!document.getElementById('btnRun').disabled`)) break; }
    await sleep(300);
    const shot = await send('Page.captureScreenshot', { format: 'png' });
    fs.mkdirSync(path.join(root, 'docs'), { recursive: true });
    fs.writeFileSync(path.join(root, 'docs/browser-demo.png'), Buffer.from(shot.data, 'base64'));
    console.log('Saved docs/browser-demo.png; page errors:', errors.length);
    if (errors.length) throw new Error('Browser exceptions: ' + errors.join(' | '));
    cleanup();
    process.exit(0);
  } catch (err) {
    console.error('VERIFY FAILED:', err.message, 'page errors:', errors);
    cleanup();
    process.exit(1);
  }
}

main();
