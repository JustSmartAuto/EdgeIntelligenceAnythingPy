#!/usr/bin/env node
// 浏览器 Demo 静态服务：页面 + 本地 TF.js + 模型目录
// 用法：node serve-demo.js --model outputs/demo [--port 8123]

const fs = require('fs');
const path = require('path');
const http = require('http');
const { parseArgs, ROOT, findManifest, log } = require('./src/common');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.css': 'text/css; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg'
};

function pickTfjs() {
  const dir = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs', 'dist');
  for (const name of ['tf.min.js', 'tf.js']) {
    const p = path.join(dir, name);
    if (fs.existsSync(p)) return p;
  }
  throw new Error('未找到 tf.min.js，请先 npm install');
}

function pickWebgpu() {
  const dir = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs-backend-webgpu', 'dist');
  for (const name of ['tf-backend-webgpu.min.js', 'tf-backend-webgpu.js']) {
    const p = path.join(dir, name);
    if (fs.existsSync(p)) return p;
  }
  return null;
}

function serveFile(res, file) {
  if (!file || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('404 Not Found');
    return;
  }
  const ext = path.extname(file).toLowerCase();
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const port = args.port || 8123;
  const modelDir = path.resolve(args.model || findManifest('outputs') || path.join(ROOT, 'outputs', 'demo'));
  if (!fs.existsSync(modelDir)) {
    console.error(`[demo] 模型目录不存在: ${modelDir}`);
    console.error('[demo] 先训练一个模型：node train.js --builtin --preset tiny --out outputs/demo');
    process.exit(1);
  }
  const tfjs = pickTfjs();
  const webgpu = pickWebgpu();
  const browserDir = path.join(ROOT, 'browser');
  const bundle = path.join(browserDir, 'minimind-o.js');
  if (!fs.existsSync(bundle)) {
    console.error('[demo] 缺少 browser/minimind-o.js，请先执行 node scripts/build_browser.js');
    process.exit(1);
  }

  const server = http.createServer((req, res) => {
    const url = decodeURIComponent((req.url || '/').split('?')[0]);
    if (url === '/' || url === '/index.html') return serveFile(res, path.join(browserDir, 'demo.html'));
    if (url === '/demo.js') return serveFile(res, path.join(browserDir, 'demo.js'));
    if (url === '/minimind-o.js') return serveFile(res, bundle);
    if (url === '/tf.js') return serveFile(res, tfjs);
    if (url === '/tf-backend-webgpu.js') {
      if (!webgpu) {
        res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
        return res.end('/* 未安装 @tensorflow/tfjs-backend-webgpu，页面会自动回退 WebGL/CPU */');
      }
      return serveFile(res, webgpu);
    }
    if (url.startsWith('/model/')) {
      const rel = url.slice('/model/'.length);
      const file = path.join(modelDir, rel);
      if (!file.startsWith(modelDir)) {
        res.writeHead(403);
        return res.end('403');
      }
      return serveFile(res, file);
    }
    if (url === '/favicon.ico') {
      res.writeHead(204);
      return res.end();
    }
    serveFile(res, null);
  });

  server.listen(port, () => {
    log(`[demo] http://127.0.0.1:${port}/  （模型: ${path.relative(ROOT, modelDir)}）`);
    log('[demo] 模型目录页内路径为 /model，可切换后端 WebGPU / WebGL / CPU');
  });
}

main();
