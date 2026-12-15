// 下载 MNIST IDX 原始文件（.gz）并解压到 data/mnist/。
// 用法: node download-data.js [--dir data/mnist]
// 数据源为 Yann LeCun 站点镜像（ossci-datasets S3，PyTorch torchvision 同源）。
// 无需额外依赖：Node 18+ 内置 fetch 与 zlib。
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const { IDX_FILES } = require('./src/data');

const BASE = 'https://ossci-datasets.s3.amazonaws.com/mnist/';

async function downloadOne(dir, name) {
  const target = path.join(dir, name);
  if (fs.existsSync(target)) {
    console.log(`已存在，跳过: ${name}`);
    return;
  }
  const url = BASE + name + '.gz';
  console.log(`下载 ${url}`);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`下载失败 ${resp.status}: ${url}`);
  const gz = Buffer.from(await resp.arrayBuffer());
  const raw = zlib.gunzipSync(gz);
  fs.writeFileSync(target, raw);
  console.log(`  -> ${target}（${raw.length} 字节）`);
}

async function main() {
  const idx = process.argv.indexOf('--dir');
  const dir = idx >= 0 && process.argv[idx + 1] ? process.argv[idx + 1] : path.join(__dirname, 'data', 'mnist');
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  for (const name of IDX_FILES) await downloadOne(dir, name);
  console.log('MNIST 数据就绪:', dir);
}

main().catch((err) => {
  console.error('下载失败（离线环境可直接使用合成数据训练：node train-webgpu.js --synthetic）:', err.message);
  process.exitCode = 1;
});
