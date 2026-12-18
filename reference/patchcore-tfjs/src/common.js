// CLI 公共逻辑（Node only）：参数解析、模型存取、主干加载
const fs = require('fs');
const path = require('path');

const tf = require('@tensorflow/tfjs');
globalThis.tf = globalThis.tf || tf;

require('./ops');
require('./weights');
require('./backbone');
require('./patchmaker');
require('./sampler');
require('./patchcore');
require('./metrics');
require('./image');
try { require('./dataset'); } catch (e) { /* 浏览器包在 Node 下无影响 */ }

const PC = globalThis.PatchCore;

function parseArgs(argv) {
  const flags = {};
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      const next = argv[i + 1];
      if (next === undefined || next.startsWith('--')) {
        flags[key] = true;
      } else {
        flags[key] = Number.isNaN(Number(next)) ? next : Number(next);
        i++;
      }
    } else {
      positional.push(a);
    }
  }
  return { flags, positional };
}

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function backboneSpec(name) {
  if (name === 'tiny') return PC.backbone.TINY_SPEC;
  if (name === 'wideresnet50' || name === 'wideresnet') return PC.backbone.DEFAULT_SPEC;
  return null;
}

// 返回 {spec, tensors, manifest, dir}
function resolveBackbone(opts) {
  const { flags } = opts;
  if (flags.model && fs.existsSync(path.join(flags.model, 'manifest.json'))) {
    return PC.weights.loadSync(flags.model);
  }
  if (flags.backboneDir && fs.existsSync(path.join(flags.backboneDir, 'manifest.json'))) {
    return PC.weights.loadSync(flags.backboneDir);
  }
  const name = flags.backbone || 'wideresnet50';
  const spec = backboneSpec(name);
  if (!spec) throw new Error(`未知主干: ${name}（可用 wideresnet50 / tiny，或传 --backboneDir <目录>）`);
  if (name === 'tiny') {
    // 小主干不依赖预训练权重，随机初始化即可用于流程/数值自检
    return PC.weights.initRandom(spec, flags.seed || 0);
  }
  const dir = path.join(__dirname, '..', 'models', name);
  if (!fs.existsSync(path.join(dir, 'manifest.json'))) {
    throw new Error(`未找到 ${dir}/manifest.json，请先运行:\n  python scripts/convert_weights.py --backbone ${name}`);
  }
  return PC.weights.loadSync(dir);
}

function modelParams(flags) {
  return {
    layers: flags.layers ? String(flags.layers).split(',') : PC.PatchCore.DEFAULTS.layers,
    patchsize: flags.patchsize || PC.PatchCore.DEFAULTS.patchsize,
    pretrainEmbedDim: flags['pretrain-dim'] || PC.PatchCore.DEFAULTS.pretrainEmbedDim,
    targetEmbedDim: flags['target-dim'] || PC.PatchCore.DEFAULTS.targetEmbedDim,
    anomalyScoreNumNN: flags.numnn || PC.PatchCore.DEFAULTS.anomalyScoreNumNN,
    smoothing: flags.smoothing === undefined ? PC.PatchCore.DEFAULTS.smoothing : flags.smoothing,
    resize: flags.resize || 256,
    imagesize: flags.imagesize || 224,
    sampler: {
      method: flags.sampler || PC.PatchCore.DEFAULTS.sampler.method,
      percentage: flags.coreset === undefined ? PC.PatchCore.DEFAULTS.sampler.percentage : flags.coreset,
      projectionDim: flags.projection || PC.PatchCore.DEFAULTS.sampler.projectionDim,
      startingPoints: flags.starts || PC.PatchCore.DEFAULTS.sampler.startingPoints,
      seed: flags.seed || 0,
    },
  };
}

function saveModel(pc, store, dir, extra = {}) {
  ensureDir(dir);
  const bank = pc.bank;
  if (!bank) throw new Error('memory bank 为空，无法保存');
  const [rows, cols] = bank.shape;
  fs.writeFileSync(path.join(dir, 'bank.bin'), Buffer.from(bank.dataSync().buffer));
  const backboneDir = store.dir ? path.relative(dir, store.dir) : '.';
  if (!store.dir) PC.weights.saveSync(store, dir);
  const model = {
    format: 'patchcore-tfjs.model.v1',
    created: new Date().toISOString(),
    backbone: {
      name: (store.manifest && store.manifest.name) || extra.backboneName || 'custom',
      dir: backboneDir,
      spec: store.spec,
    },
    params: pc.params,
    bank: { file: 'bank.bin', rows, cols },
    stats: extra.stats || {},
  };
  fs.writeFileSync(path.join(dir, 'model.json'), JSON.stringify(model, null, 2));
  return model;
}

function loadModel(dir) {
  const modelPath = path.join(dir, 'model.json');
  if (!fs.existsSync(modelPath)) throw new Error(`模型不存在: ${modelPath}`);
  const model = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
  let store;
  if (model.backbone.dir) {
    const bdir = path.resolve(dir, model.backbone.dir);
    if (!fs.existsSync(path.join(bdir, 'manifest.json'))) {
      throw new Error(`主干权重缺失: ${bdir}（请重新运行 scripts/convert_weights.py）`);
    }
    store = PC.weights.loadSync(bdir);
  } else {
    store = PC.weights.initRandom(model.backbone.spec, 0);
  }
  const pc = new PC.PatchCore(store, model.params);
  const bin = fs.readFileSync(path.join(dir, model.bank.file));
  const data = new Float32Array(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
  pc.setBank(tf.tensor2d(data, [model.bank.rows, model.bank.cols]));
  return { pc, model, store };
}

function now() {
  return Date.now();
}

function fmtMs(ms) {
  return ms < 1000 ? `${ms.toFixed(0)}ms` : `${(ms / 1000).toFixed(2)}s`;
}

module.exports = {
  tf,
  PC,
  parseArgs,
  ensureDir,
  resolveBackbone,
  modelParams,
  saveModel,
  loadModel,
  backboneSpec,
  now,
  fmtMs,
};
