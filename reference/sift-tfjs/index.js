/*
 * index.js —— Node 入口：按依赖顺序加载各模块，返回合并后的 SiftTFJS API。
 * 浏览器中请直接用 <script> 按顺序引入 src/*.js（见 index.html）。
 */
require('./src/gaussian.js');
require('./src/sift.js');
require('./src/matcher.js');
require('./src/bovw.js');
module.exports = global.SiftTFJS;
