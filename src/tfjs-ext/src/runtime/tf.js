'use strict';

/**
 * TFJS 加载器。
 *
 * 默认加载 `@tensorflow/tfjs`；测试或离线环境可通过 `TFJS_PATH`
 * 指向本地 node_modules 中的 tfjs 入口，避免依赖 npm install。
 */
function loadTf() {
  const spec = process.env.TFJS_PATH || '@tensorflow/tfjs';
  return require(spec);
}

module.exports = loadTf();
