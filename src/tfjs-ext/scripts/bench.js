'use strict';

const path = require('path');
process.env.TFJS_PATH = process.env.TFJS_PATH || path.resolve(
  __dirname,
  '../../../reference/patchcore-tfjs/node_modules/@tensorflow/tfjs',
);

const tf = require('../src/runtime/tf');
const ops = require('../src/ops');
const { mathAttention, chunkedAttention } = require('../src/algorithms/attention');
const { benchmarkCases } = require('../src/benchmark/bench');

async function main() {
  await tf.setBackend('cpu');
  await tf.ready();

  const gate = tf.randomNormal([1, 64, 64, 256]);
  const up = tf.randomNormal([1, 64, 64, 256]);
  const x = tf.randomNormal([1, 64, 64, 256]);
  const res = tf.randomNormal([1, 64, 64, 256]);
  const q = tf.randomNormal([1, 4, 256, 64]);
  const k = tf.randomNormal([1, 4, 256, 64]);
  const v = tf.randomNormal([1, 4, 256, 64]);

  const results = await benchmarkCases([
    { name: 'siluMul 1x64x64x256', fn: () => ops.siluMul(gate, up), warmup: 2, iterations: 10 },
    { name: 'fusedDropoutAddLN 1x64x64x256', fn: () => ops.fusedDropoutAddNorm(x, res, { rate: 0 }), warmup: 2, iterations: 10 },
    { name: 'blurPool 1x64x64x256', fn: () => ops.blurPool2d(x, { stride: 2 }), warmup: 2, iterations: 10 },
    { name: 'attention math 1x4x256x64', fn: () => mathAttention(q, k, v), warmup: 2, iterations: 10 },
    { name: 'attention chunked 1x4x256x64', fn: () => chunkedAttention(q, k, v, { chunkSize: 64 }), warmup: 2, iterations: 10 },
  ]);

  console.log('name\tmedian(ms)\tp95(ms)');
  for (const r of results) console.log(`${r.name}\t${r.median.toFixed(2)}\t${r.p95.toFixed(2)}`);

  [gate, up, x, res, q, k, v].forEach((t) => t.dispose());
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
