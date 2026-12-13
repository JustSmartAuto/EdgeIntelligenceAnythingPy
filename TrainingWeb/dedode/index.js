/*
 * index.js —— Node 入口：按依赖顺序加载各模块，返回合并后的 DeDoDeTFJS API。
 * 浏览器请按同样顺序用 <script> 引入 src/*.js（见 index.html）。
 */
require('./src/ops.js');
require('./src/detector.js');
require('./src/targets.js');
require('./src/losses.js');
require('./src/augment.js');
require('./src/train.js');
require('./src/inference.js');
module.exports = globalThis.DeDoDeTFJS;
