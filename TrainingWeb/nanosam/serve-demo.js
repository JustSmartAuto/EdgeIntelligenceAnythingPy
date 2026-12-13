// Demo 静态服务器：提供页面、TF.js、模型权重、PyTorch 参考数据与示例图
// 用法: node serve-demo.js [--port 8888]
const fs = require('fs');
const path = require('path');
const http = require('http');
const { config, ROOT } = require('./config');

function argValue(name, fallback) {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx === -1 || !process.argv[idx + 1]) return fallback;
  const v = process.argv[idx + 1];
  return Number.isNaN(Number(v)) ? v : Number(v);
}

// TF.js 离线资源：优先本地 node_modules，其次复用同仓参考工程 / TrainingWeb/vendor
function findTfjs() {
  const candidates = [
    path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs', 'dist'),
    path.join(ROOT, '..', 'vit-mnist-tfjs_2612111155', 'vit-mnist-tfjs', 'node_modules', '@tensorflow', 'tfjs', 'dist'),
  ];
  const webgpuCandidates = [
    path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs-backend-webgpu', 'dist'),
    path.join(ROOT, '..', 'vit-mnist-tfjs_2612111155', 'vit-mnist-tfjs', 'node_modules', '@tensorflow', 'tfjs-backend-webgpu', 'dist'),
  ];
  const vendor = path.join(ROOT, '..', '..', 'TrainingWeb', 'vendor', 'tfjs');
  const pick = (dirs, names) => {
    for (const dir of dirs) {
      for (const name of names) {
        const p = path.join(dir, name);
        if (fs.existsSync(p)) return p;
      }
    }
    return null;
  };
  const tfjs = pick(candidates, ['tf.min.js', 'tf.js'])
    || pick([vendor], ['tf.min.js', 'tf.js']);
  const webgpu = pick(webgpuCandidates, ['tf-backend-webgpu.min.js', 'tf-backend-webgpu.js'])
    || pick([vendor], ['tf-backend-webgpu.min.js', 'tf-backend-webgpu.js']);
  if (!tfjs) throw new Error('未找到 tf.min.js，请先 npm install 或确认 TrainingWeb/vendor/tfjs 存在');
  if (!webgpu) throw new Error('未找到 tf-backend-webgpu.js，WebGPU 后端不可用');
  return { tfjs, webgpu };
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.f32': 'application/octet-stream',
  '.u8': 'application/octet-stream',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
};

function serveFile(res, file) {
  if (!fs.existsSync(file) || !fs.statSync(file).isFile()) {
    res.writeHead(404);
    res.end('not found');
    return;
  }
  res.writeHead(200, {
    'Content-Type': MIME[path.extname(file)] || 'application/octet-stream',
    'Content-Length': fs.statSync(file).size,
    'Cache-Control': 'no-store',
  });
  fs.createReadStream(file).pipe(res);
}

function main() {
  const port = argValue('port', config.port);
  const { tfjs, webgpu } = findTfjs();

  const manifest = path.join(config.modelDir, config.manifestName);
  const weights = path.join(config.modelDir, config.weightsName);
  if (!fs.existsSync(weights)) {
    console.error(`权重不存在: ${weights}\n请先运行: python scripts/convert_weights.py`);
    process.exit(1);
  }

  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(req.url.split('?')[0]);
    if (url === '/' || url === '/index.html') return serveFile(res, path.join(ROOT, 'browser', 'demo.html'));
    if (url === '/tf.js') return serveFile(res, tfjs);
    if (url === '/tf-backend-webgpu.js') return serveFile(res, webgpu);
    if (url === '/demo.js') return serveFile(res, path.join(ROOT, 'browser', 'demo.js'));
    if (url.startsWith('/src/')) {
      const file = path.join(ROOT, url.replace(/^\//, ''));
      if (!file.startsWith(path.join(ROOT, 'src'))) { res.writeHead(403); res.end(); return; }
      return serveFile(res, file);
    }
    if (url === '/models/manifest.json') return serveFile(res, manifest);
    if (url === '/models/weights.bin') return serveFile(res, weights);
    if (url.startsWith('/models/reference/')) {
      const file = path.join(config.refDir, path.basename(url));
      return serveFile(res, file);
    }
    if (url === '/assets/dogs.jpg') {
      return serveFile(res, path.join(ROOT, '..', 'nvidia-docs', 'nanosam-main', 'assets', 'dogs.jpg'));
    }
    res.writeHead(404);
    res.end('not found');
  });

  server.listen(port, '127.0.0.1', () => {
    console.log(`Demo 服务已启动: http://127.0.0.1:${port}/`);
    console.log(`  权重: ${weights}`);
    console.log(`  tfjs: ${tfjs}`);
    console.log('  按 Ctrl+C 停止');
  });
}

main();
