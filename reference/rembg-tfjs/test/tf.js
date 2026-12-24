/**
 * 统一获取 tf 命名空间。
 *
 * 参考工程默认不带 node_modules（体积大且被 .gitignore 忽略），所以：
 *   1. 优先用本目录安装的 @tensorflow/tfjs；
 *   2. 退回仓库里已有的其他参考工程的 tfjs 副本（离线机器常见）；
 *   3. 都没有时报错并给出安装提示。
 */

const path = require('path');

function loadTf() {
  const candidates = [
    '@tensorflow/tfjs',
    path.join(__dirname, '..', '..', 'sift-tfjs', 'node_modules', '@tensorflow', 'tfjs'),
    path.join(__dirname, '..', '..', 'patchcore-tfjs', 'node_modules', '@tensorflow', 'tfjs'),
  ];
  const errors = [];
  for (const candidate of candidates) {
    try {
      // eslint-disable-next-line global-require, import/no-dynamic-require
      const mod = require(candidate);
      if (mod && mod.tensor) return mod;
    } catch (err) {
      errors.push(`${candidate}: ${err.message}`);
    }
  }
  throw new Error(
    '找不到 @tensorflow/tfjs。请先在本目录执行 npm install，'
    + '或设置 NODE_PATH 指向已有的 tfjs 安装。\n'
    + errors.join('\n'),
  );
}

module.exports = { loadTf };
