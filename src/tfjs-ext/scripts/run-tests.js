'use strict';

const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const root = path.resolve(__dirname, '..');
process.env.TFJS_PATH = process.env.TFJS_PATH || path.resolve(
  root,
  '../../reference/patchcore-tfjs/node_modules/@tensorflow/tfjs',
);

const files = fs.readdirSync(path.join(root, 'test'))
  .filter((name) => name.endsWith('.test.js'))
  .map((name) => path.join('test', name));

const result = spawnSync(process.execPath, ['--test', ...files], {
  cwd: root,
  stdio: 'inherit',
  env: process.env,
});
process.exit(result.status ?? 1);
