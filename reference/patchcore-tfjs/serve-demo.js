// Demo 静态服务器：页面 + TF.js 本地资源 + 模型（bank）+ 主干权重 + 测试样例
// 用法:
//   node serve-demo.js --model outputs/models/bottle --backbone models/wideresnet50 \
//                      --data data/mvtec --class bottle [--port 8899]
const fs = require('fs');
const path = require('path');
const http = require('http');
const { config, ROOT } = require('./config');
const { PC } = require('./src/common');

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  if (i === -1 || !process.argv[i + 1]) return fallback;
  const v = process.argv[i + 1];
  return Number.isNaN(Number(v)) ? v : Number(v);
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
};

function pickTfjs() {
  const tfDir = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs', 'dist');
  const wgpuDir = path.join(ROOT, 'node_modules', '@tensorflow', 'tfjs-backend-webgpu', 'dist');
  const candidates = (dir, names) => {
    for (const n of names) {
      const p = path.join(dir, n);
      if (fs.existsSync(p)) return p;
    }
    return null;
  };
  const tfjs = candidates(tfDir, ['tf.min.js', 'tf.js']);
  const webgpu = candidates(wgpuDir, ['tf-backend-webgpu.min.js', 'tf-backend-webgpu.js']);
  if (!tfjs) throw new Error('未找到 tf.min.js，请先 npm install');
  if (!webgpu) throw new Error('未找到 tf-backend-webgpu.js，请先 npm install');
  return { tfjs, webgpu };
}

function serveFile(res, file, cache = 'no-store') {
  if (!fs.existsSync(file) || !fs.statSync(file).isFile()) {
    res.writeHead(404);
    res.end('not found');
    return;
  }
  res.writeHead(200, {
    'Content-Type': MIME[path.extname(file).toLowerCase()] || 'application/octet-stream',
    'Content-Length': fs.statSync(file).size,
    'Cache-Control': cache,
  });
  fs.createReadStream(file).pipe(res);
}

function json(res, value) {
  const body = Buffer.from(JSON.stringify(value));
  res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Content-Length': body.length });
  res.end(body);
}

function main() {
  const port = arg('port', config.port);
  const modelDir = path.resolve(arg('model', path.join('outputs', 'models', 'bottle')));
  const backboneDir = path.resolve(arg('backbone', path.join('models', 'wideresnet50')));
  const dataDir = path.resolve(arg('data', path.join('data', 'mvtec')));
  const classname = arg('class', 'bottle');

  if (!fs.existsSync(path.join(modelDir, 'model.json'))) {
    console.error(`模型不存在: ${modelDir}/model.json\n请先运行: node train.js --data <mvtec> --class ${classname} --out ${modelDir}`);
    process.exit(1);
  }
  const { tfjs, webgpu } = pickTfjs();

  // 测试样例（供页面“随机测试样例”使用）
  const samples = [];
  try {
    const ds = PC.dataset.scan(dataDir, String(classname));
    ds.test.forEach((item, i) => {
      samples.push({ url: `/sample/${i}.png`, label: item.label, name: path.basename(item.path) });
    });
  } catch (e) {
    /* 没有数据集时仅支持手动上传 */
  }
  const sampleByIndex = (() => {
    try {
      return PC.dataset.scan(dataDir, String(classname)).test;
    } catch (e) {
      return [];
    }
  })();

  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(req.url.split('?')[0]);
    if (url === '/' || url === '/index.html') return serveFile(res, path.join(ROOT, 'browser', 'demo.html'));
    if (url === '/demo.js') return serveFile(res, path.join(ROOT, 'browser', 'demo.js'));
    if (url === '/tf.js') return serveFile(res, tfjs, 'public, max-age=86400');
    if (url === '/tf-backend-webgpu.js') return serveFile(res, webgpu, 'public, max-age=86400');
    if (url === '/samples.json') return json(res, samples);

    if (url === '/model/model.json') return serveFile(res, path.join(modelDir, 'model.json'));
    if (url === '/model/bank.bin') return serveFile(res, path.join(modelDir, 'bank.bin'));
    if (url === '/backbone/manifest.json') return serveFile(res, path.join(backboneDir, 'manifest.json'));
    if (url === '/backbone/weights.bin') return serveFile(res, path.join(backboneDir, 'weights.bin'));

    if (url.startsWith('/src/')) {
      const file = path.resolve(ROOT, url.replace(/^\//, ''));
      if (!file.startsWith(path.join(ROOT, 'src') + path.sep)) {
        res.writeHead(403);
        res.end();
        return;
      }
      return serveFile(res, file);
    }
    if (url.startsWith('/sample/')) {
      const idx = Number(url.replace('/sample/', '').replace('.png', ''));
      const item = sampleByIndex[idx];
      if (!item) {
        res.writeHead(404);
        res.end('no sample');
        return;
      }
      return serveFile(res, item.path);
    }
    res.writeHead(404);
    res.end('not found');
  });

  server.listen(port, '127.0.0.1', () => {
    console.log(`Demo: http://127.0.0.1:${port}/`);
    console.log(`  模型: ${modelDir}`);
    console.log(`  主干: ${backboneDir}`);
    console.log(`  样例: ${samples.length} 张（${dataDir}/${classname}/test）`);
  });
}

main();
