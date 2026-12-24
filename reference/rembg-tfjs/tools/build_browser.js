#!/usr/bin/env node
/**
 * 把 src/*.js 打成一个浏览器可直接 <script> 引入的 IIFE 包。
 *
 * 源码是 CommonJS（Node 侧测试与 CLI 都用它），浏览器里没有 require，
 * 这里用最小实现的内置模块表来兼容，不引入打包器依赖。
 *
 * 用法：node tools/build_browser.js
 * 产物：demo/rembg.bundle.js（暴露 window.RembgTfjs）
 */

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const SRC = path.join(ROOT, 'src');
const ORDER = ['preprocess', 'postprocess', 'cutout', 'graph', 'session', 'png', 'index'];

const entries = ORDER.map((name) => {
  const file = path.join(SRC, `${name}.js`);
  return `  ${JSON.stringify(`${name}.js`)}: function (require, module, exports) {\n${fs.readFileSync(file, 'utf8')}\n  }`;
});

const bundle = `/* 由 tools/build_browser.js 自动生成，请勿手改 */
(function (global) {
  const modules = {
${entries.join(',\n')}
  };
  const cache = {};

  function normalize(name) {
    if (name.startsWith('./')) name = name.slice(2);
    if (!name.endsWith('.js')) name += '.js';
    return name;
  }

  function require(name) {
    if (name === '@tensorflow/tfjs') {
      if (!global.tf) throw new Error('浏览器环境需要先引入 TensorFlow.js');
      return global.tf;
    }
    const key = normalize(name);
    if (cache[key]) return cache[key].exports;
    const factory = modules[key];
    if (!factory) throw new Error('找不到模块 ' + name);
    const mod = { exports: {} };
    cache[key] = mod;
    factory(require, mod, mod.exports);
    return mod.exports;
  }

  global.RembgTfjs = require('./index.js');
})(typeof window !== 'undefined' ? window : globalThis);
`;

const out = path.join(ROOT, 'demo', 'rembg.bundle.js');
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, bundle, 'utf8');
console.log(`已生成 ${out}（${(bundle.length / 1024).toFixed(1)} KB，${ORDER.length} 个模块）`);
