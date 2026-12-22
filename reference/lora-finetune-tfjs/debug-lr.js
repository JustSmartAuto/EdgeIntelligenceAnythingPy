const { useBackend } = require('./src/common');
const { buildTinyCNN } = require('./src/models');
const { wrapChain } = require('./src/wrap');
const data = require('./src/data');
const { finetune } = require('./src/trainer');

(async () => {
  await useBackend('cpu');
  for (const rank of [8, 16]) {
    const ds = data.synthetic({ classes: 3, perClass: 20, size: 32, seed: 3 });
    const p = data.split(ds, 0.3, 5);
    const tr = data.toTensors(p.train);
    const va = data.toTensors(p.val);
    const base = buildTinyCNN({ inputSize: 32, classes: 3 });
    const h = wrapChain(base, { rank, alpha: rank * 2, targets: ['dense'], seed: 7 });
    const r = await finetune({
      handle: h, train: tr, val: va, steps: 120, epochs: 1, batchSize: 8,
      lr: 0.003, minLr: 0.0005, warmup: 0.1, l2: 0, clipNorm: 1,
      auxWeight: 0, classes: 3, seed: 3,
    });
    console.log('rank', rank, 'trainLoss', r.history[r.history.length - 1].loss.toFixed(3),
      'trainAcc', r.history[r.history.length - 1].acc.toFixed(2),
      'valAcc', r.val.acc.toFixed(3), 'params', r.trainableParams);
    tr.xs.dispose(); tr.ys.dispose(); va.xs.dispose(); va.ys.dispose();
  }
})();
