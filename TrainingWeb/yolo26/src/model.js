// model.js —— YAML → 模型构建，对齐 ultralytics/nn/tasks.py parse_model
(function (global) {
  'use strict';
  const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
  if (!TF) throw new Error('model.js 需要全局 tf');
  const NS = global.YOLO26;
  const { Module } = NS.core;
  const { makeDivisible } = NS.core;
  const { Conv, ConvBias, DWConv, Concat, Upsample } = NS.layers;
  const { Bottleneck, C2f, C3, C3k2, SPPF, C2PSA } = NS.blocks;
  const { Detect } = NS.head;
  const { Classify, SemanticSegment } = NS.head;

  // 模块名 → 类
  const REGISTRY = {
    Conv, ConvBias, DWConv, Concat, Upsample,
    Bottleneck, C2f, C3, C3k2, SPPF, C2PSA, Detect,
    Classify, SemanticSegment,
    'nn.Upsample': Upsample,
  };
  const BASE_MODULES = new Set(['Conv', 'ConvBias', 'DWConv', 'Bottleneck', 'SPPF', 'C2f', 'C3k2', 'C3', 'C2PSA']);
  const REPEAT_MODULES = new Set(['Bottleneck', 'C2f', 'C3k2', 'C3', 'C2PSA']);

  function resolveArgs(args, locals) {
    return args.map((a) => {
      if (typeof a === 'string' && Object.prototype.hasOwnProperty.call(locals, a)) return locals[a];
      return a;
    });
  }

  // 取数组元素，-1 表示最后一个（对齐 ultralytics 中 f=-1 的语义）
  function at(arr, idx) { return arr[idx === -1 ? arr.length - 1 : idx]; }

  // 解析配置，返回构建好的层列表与元信息（不实例化权重，仅结构）
  function parseConfig(d, inCh, scale) {
    inCh = inCh || 3;
    const scales = d.scales || {};
    const scaleKeys = Object.keys(scales).sort();
    const chosen = scale && scales[scale] ? scale : (d.scale || scaleKeys[0] || 'n');
    const scalars = scales[chosen] || [1, 1, 1024];
    const depth = scalars[0], width = scalars[1], maxChannels = scalars[2];

    const nc = (typeof d.nc === 'number') ? d.nc : 80;
    const reg_max = d.reg_max == null ? 16 : d.reg_max;
    const end2end = !!d.end2end;
    const anchors = d.anchors;

    const locals = { nc, reg_max, end2end, anchors };
    let legacy = true;

    const rows = (d.backbone || []).concat(d.head || []);
    const layers = [];
    const save = [];
    let ch = [inCh];
    let strides = [1];
    let c2 = inCh;

    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      let f = row[0], n = row[1], mName = row[2], args = resolveArgs(row[3] || [], locals).slice();
      const fList = Array.isArray(f) ? f : [f];

      // 深度缩放
      const n_ = n > 1 ? Math.max(Math.round(n * depth), 1) : n;
      n = n_;

      const mClass = REGISTRY[mName] || (mName && mName.startsWith('nn.') ? REGISTRY['nn.' + mName.slice(3)] : null);
      if (!mClass) throw new Error('parseConfig: 未实现的模块 "' + mName + '"（第 ' + i + ' 层）');

      let c1;
      let inStride = Array.isArray(f) ? at(strides, f[0]) : at(strides, f);

      if (BASE_MODULES.has(mName)) {
        c1 = Array.isArray(f) ? ch.reduce((s, x) => s + x, 0) : ch[f === -1 ? ch.length - 1 : f];
        c2 = args[0];
        c2 = makeDivisible(Math.min(c2, maxChannels) * width, 8);
        args = [c1, c2].concat(args.slice(1));
        if (REPEAT_MODULES.has(mName)) {
          args.splice(2, 0, n); // 插入 n
          n = 1;
        }
        if (mName === 'C3k2') {
          legacy = false;
          if (['m', 'l', 'x'].indexOf(chosen) >= 0) {
            if (args.length > 3) args[3] = true; else args.push(true);
          }
        }
      } else if (mName === 'Concat' || mName === 'Concat') {
        c2 = fList.reduce((s, x) => s + ch[x === -1 ? ch.length - 1 : x], 0);
        args = [];
      } else if (mName === 'Detect') {
        args = args.concat([reg_max, end2end, fList.map((x) => ch[x === -1 ? ch.length - 1 : x])]);
        // legacy 在构建时赋值
      } else if (mName === 'Classify') {
        c1 = at(ch, f);
        c2 = nc;
        args = [c1, nc].concat(args.slice(1));
      } else if (mName === 'SemanticSegment') {
        const featChs = fList.map((x) => ch[x === -1 ? ch.length - 1 : x]);
        c1 = featChs[0];
        c2 = c1;
        args = [nc, featChs];
      } else if (mName === 'nn.Upsample' || mName === 'Upsample') {
        c2 = ch[f === -1 ? ch.length - 1 : f];
        args = [];
      } else {
        c2 = ch[f === -1 ? ch.length - 1 : f];
        args = [];
      }

      // 实例化模块（可能外层 n>1 套 Sequential —— 此处 n 已在 repeat 模块中置 1，仅非 repeat 层可能 >1）
      let module;
      if (n > 1) {
        const { Sequential } = NS.core;
        const subs = [];
        for (let k = 0; k < n; k++) subs.push(new mClass(...args));
        module = new Sequential(subs);
      } else {
        module = new mClass(...args);
      }
      if (mName === 'Detect') {
        module.legacy = legacy;
        module.stride = fList.map((x) => strides[x === -1 ? strides.length - 1 : x]);
        module.nc = nc;
      }
      if (mName === 'SemanticSegment') module.stride = fList.map((x) => strides[x === -1 ? strides.length - 1 : x]);

      // stride 传播
      let outStride = inStride;
      if (mName === 'Conv') {
        const s = args[3] || 1; // Conv(c1,c2,k,s,...)
        outStride = inStride * s;
      } else if (mName === 'nn.Upsample' || mName === 'Upsample') {
        outStride = inStride / (args[0] || 2);
      } else if (mName === 'Concat') {
        outStride = inStride;
      }
      // SPPF / C2f / C3k2 / C2PSA / Detect 保持输入 stride

      const item = { i, f, n: n_, module, type: mName, args, c1, c2, save: [] };
      for (const x of fList) if (x !== -1) save.push(x % i);
      layers.push(item);

      if (i === 0) { ch = []; strides = []; }
      ch.push(c2);
      strides.push(outStride);
    }

    return {
      layers, save: Array.from(new Set(save)).sort((a, b) => a - b),
      ch, strides, nc, reg_max, end2end, scale: chosen,
      layerCount: layers.length,
      legacy,
    };
  }

  // ---------- YOLOModel：前向执行器 ----------
  class YOLOModel extends Module {
    constructor(parsed, inCh) {
      super();
      this.parsed = parsed;
      this.inCh = inCh || 3;
      this.layers = parsed.layers;
      for (let i = 0; i < this.layers.length; i++) this.sub('L' + i, this.layers[i].module);
      this.stride = parsed.strides;
      this.nc = parsed.nc;
      this.reg_max = parsed.reg_max;
      this.end2end = parsed.end2end;
      this.scale = parsed.scale;
      this._detect = this.layers[this.layers.length - 1].module;
    }
    get detect() { return this._detect; }
    setTraining(v) { this.setTrainingDeep(!!v); }

    forward(x) {
      // 对齐 ultralytics BaseModel._predict_once：
      //   y[j] = 第 j 层输出；f=-1 取上一层输出（运行变量 x），f=整数取 y[f]。
      return TF.tidy(() => {
        const y = [];
        for (let i = 0; i < this.layers.length; i++) {
          const layer = this.layers[i];
          let input;
          if (Array.isArray(layer.f)) {
            input = layer.f.map((ix) => (ix === -1 ? x : y[ix]));
          } else {
            input = layer.f === -1 ? x : y[layer.f];
          }
          x = layer.module.forward(input);
          y.push(x);
        }
        return x;
      });
    }

    summary() {
      const rows = [];
      let total = 0;
      for (const layer of this.layers) {
        const np = layer.module.numParams();
        total += np;
        rows.push({ i: layer.i, from: JSON.stringify(layer.f), n: layer.n, params: np, type: layer.type, args: JSON.stringify(layer.args) });
      }
      return { layers: rows, totalParams: total, layerCount: this.layers.length };
    }
  }

  function buildModel(config, inCh, scale) {
    const parsed = parseConfig(config, inCh, scale);
    return new YOLOModel(parsed, inCh);
  }

  // 浏览器/Node 加载 YAML 文本（Node 下优先走 fs，避免 fetch 无法解析本地路径）
  async function loadYaml(path) {
    const isNode = typeof process !== 'undefined' && process.versions && process.versions.node;
    if (isNode) {
      const fs = require('fs');
      return fs.readFileSync(path, 'utf8');
    }
    const resp = await fetch(path);
    if (!resp.ok) throw new Error('fetch 失败: ' + path + ' (' + resp.status + ')');
    return await resp.text();
  }

  NS.model = { parseConfig, buildModel, loadYaml, YOLOModel, REGISTRY };
})(typeof window !== 'undefined' ? window : globalThis);
