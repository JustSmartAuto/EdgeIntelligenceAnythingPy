// index.js —— yolo26-tfjs 入口
// 浏览器：按顺序 <script src="src/*.js"> 加载后，所有模块挂在 window.YOLO26。
// Node：按依赖顺序 require，最终导出全局命名空间。
(function (global) {
  'use strict';
  if (typeof require !== 'undefined' && typeof module !== 'undefined') {
    const path = require('path');
    const base = __dirname;
    require(path.join(base, 'src', 'core.js'));
    require(path.join(base, 'src', 'ops.js'));
    require(path.join(base, 'src', 'block.js'));
    require(path.join(base, 'src', 'head.js'));
    require(path.join(base, 'src', 'heads.js'));
    require(path.join(base, 'src', 'yaml.js'));
    require(path.join(base, 'src', 'model.js'));
    module.exports = global.YOLO26;
  }
  const NS = global.YOLO26;

  // 便捷构建：从 YAML 文本直接生成模型
  NS.buildFromYamlText = function (yamlText, opts) {
    opts = opts || {};
    const cfg = NS.yaml.parseYaml(yamlText);
    if (opts.nc) cfg.nc = opts.nc;
    if (opts.end2end != null) cfg.end2end = !!opts.end2end;
    return NS.model.buildModel(cfg, opts.inCh || 3, opts.scale);
  };

  NS.buildFromYaml = async function (yamlPath, opts) {
    const text = await NS.model.loadYaml(yamlPath);
    return NS.buildFromYamlText(text, opts);
  };
})(typeof window !== 'undefined' ? window : globalThis);
