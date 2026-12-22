// CLI 公共逻辑：参数解析、后端初始化、路径与模型定位。

const fs = require('fs');
const path = require('path');
const { tf } = require('./ops');

const ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(ROOT, '..', '..');
const DEFAULT_TOKENIZER_DIR = path.join(ROOT, '..', 'minimind-o-master', 'model');
const DEFAULT_MODEL_DIR = path.join(ROOT, 'models');
const DEFAULT_OUTPUT_DIR = path.join(ROOT, 'outputs');

/** 解析 `--key value` / `--flag` / `--key=value` */
function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) continue;
    const eq = a.indexOf('=');
    if (eq > 0) {
      args[a.slice(2, eq)] = coerce(a.slice(eq + 1));
      continue;
    }
    const key = a.slice(2);
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) {
      args[key] = true;
    } else {
      args[key] = coerce(next);
      i += 1;
    }
  }
  return args;
}

function coerce(v) {
  if (v === 'true') return true;
  if (v === 'false') return false;
  const n = Number(v);
  return Number.isFinite(n) && v.trim() !== '' ? n : v;
}

/**
 * 初始化 TF.js 后端。
 * name=auto 时优先使用已安装的 @tensorflow/tfjs-node（原生后端，训练快一个量级），
 * 否则回退纯净 JS 的 cpu；浏览器侧由页面自行 setBackend('webgpu'|'webgl')。
 */
async function initBackend(name = 'auto') {
  let target = name;
  if (target === 'auto') {
    try {
      require('@tensorflow/tfjs-node');
      target = 'tensorflow';
    } catch (e) {
      target = 'cpu';
    }
  }
  if (target === 'webgpu') {
    try {
      require('@tensorflow/tfjs-backend-webgpu');
    } catch (e) {
      target = 'cpu';
    }
  }
  try {
    await tf.setBackend(target);
  } catch (e) {
    await tf.setBackend('cpu');
  }
  await tf.ready();
  return tf.getBackend();
}

/** 在目录中查找 `*.manifest.json`（优先 model） */
function findManifest(dir) {
  if (!fs.existsSync(dir)) return null;
  const files = fs.readdirSync(dir).filter((f) => f.endsWith('.manifest.json'));
  if (!files.length) return null;
  const preferred = files.find((f) => f.startsWith('model'));
  return path.join(dir, (preferred || files[0]).replace('.manifest.json', ''));
}

/** 显示参数规模 */
function formatParams(params) {
  let total = 0;
  for (const t of params.values()) total += t.size;
  return `${(total / 1e6).toFixed(2)}M`;
}

function log(...parts) {
  console.log(...parts);
}

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

/** 把 tokenizer 文件复制到模型目录，便于浏览器 Demo 单目录加载 */
function copyTokenizer(tokenizerDir, targetDir) {
  for (const f of ['tokenizer.json', 'tokenizer_config.json']) {
    const src = path.join(tokenizerDir, f);
    if (fs.existsSync(src)) fs.copyFileSync(src, path.join(targetDir, f));
  }
}

module.exports = {
  ROOT,
  REPO_ROOT,
  DEFAULT_TOKENIZER_DIR,
  DEFAULT_MODEL_DIR,
  DEFAULT_OUTPUT_DIR,
  parseArgs,
  initBackend,
  findManifest,
  formatParams,
  log,
  ensureDir,
  copyTokenizer
};
