// core.js —— Module 基类与通用工具（对齐 PyTorch nn.Module 的参数登记/统计语义）
// UMD：浏览器挂在 window.YOLO26，Node 挂在 globalThis.YOLO26
(function (global) {
  'use strict';
  const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
  if (!TF) throw new Error('core.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');
  const NS = global.YOLO26 || (global.YOLO26 = {});

  // ---------- 工具函数 ----------
  function makeDivisible(x, divisor) {
    divisor = divisor || 8;
    return Math.max(divisor, Math.ceil(x / divisor) * divisor);
  }

  // 对齐 ultralytics.utils.torch_utils.make_divisible
  function makeDivisibleFloor(x, divisor) {
    divisor = divisor || 8;
    return Math.max(divisor, Math.floor(x / divisor + 0.5) * divisor);
  }

  function autopad(k, p, d) {
    d = d || 1;
    const ks = Array.isArray(k) ? k.slice() : [k];
    if (d > 1) { for (let i = 0; i < ks.length; i++) ks[i] = d * (ks[i] - 1) + 1; }
    if (p === null || p === undefined) {
      const ps = ks.map((x) => Math.floor(x / 2));
      return Array.isArray(k) ? ps : ps[0];
    }
    return p;
  }

  function gcd(a, b) {
    a = Math.abs(a); b = Math.abs(b);
    while (b) { const t = b; b = a % b; a = t; }
    return a;
  }

  // 参数初始化：用 0 初始化可获得确定性输出且不占用大量随机数生成时间；
  // 仅做结构/shape/参数量验证时足够。训练可替换为 He 正态。
  function zerosInit(shape) { return TF.zeros(shape); }

  // TF.js 引擎要求变量名全局唯一，用计数器保证不冲突
  let _varCounter = 0;
  function uniqueName(name) { return (name || 'p') + '_' + (_varCounter++); }

  // ---------- Module 基类 ----------
  // 与 PyTorch 的差异：TF.js 没有自动子模块发现，需要显式 register。
  // 参数量统计递归累加：本模块 addParam 注册的张量 + 子模块。
  class Module {
    constructor() {
      this._subs = [];   // 子 Module
      this._children = []; // { name, mod }，用于参数命名与导出
      this._params = []; // 本模块的 tf.Variable
      this._buffers = []; // 不可训练参数（如 BN running_mean/var、DFL 积分核），参与 dispose 但不计入 numParams
      this.training = false;
    }
    sub(name, mod) {
      // 若同名子模块已存在（如 C3k2 在 super() 后重建 m），先移除并释放旧模块，
      // 避免旧模块的参数仍被 _subs 递归统计，导致参数量重复计算。
      if (this[name] instanceof Module) {
        const old = this[name];
        const idx = this._subs.indexOf(old);
        if (idx >= 0) this._subs.splice(idx, 1);
        const ci = this._children.findIndex((c) => c.name === name);
        if (ci >= 0) this._children.splice(ci, 1);
        try { old.dispose(); } catch (e) {}
      }
      this[name] = mod;
      if (mod instanceof Module) {
        this._subs.push(mod);
        this._children.push({ name: name, mod: mod });
      }
      return mod;
    }
    addParam(name, shape, trainable) {
      const v = TF.variable(zerosInit(shape), trainable !== false, uniqueName(name));
      this[name] = v;
      this._params.push(v);
      return v;
    }
    addBuffer(name, tensor) {
      // 不可训练常量（仍需随模块 dispose）
      const v = TF.variable(tensor, false, uniqueName(name));
      this[name] = v;
      this._buffers.push(v);
      return v;
    }
    numParams() {
      let n = 0;
      for (const p of this._params) n += p.size;
      for (const s of this._subs) n += s.numParams();
      return n;
    }
    params() {
      let out = this._params.slice();
      for (const s of this._subs) out = out.concat(s.params());
      return out;
    }
    dispose() {
      for (const p of this._params) { try { p.dispose(); } catch (e) {} }
      for (const b of this._buffers) { try { b.dispose(); } catch (e) {} }
      for (const s of this._subs) s.dispose();
    }
    // 训练/推理模式递归切换（Conv 的 BatchNorm 与 Classify 的 Dropout 依赖该标记）
    setTrainingDeep(value) {
      this.training = !!value;
      for (const s of this._subs) s.setTrainingDeep(value);
    }
    // 导出/导入用的扁平参数表：按注册顺序递归收集参数与 buffer
    stateEntries(prefix) {
      prefix = prefix || '';
      let out = [];
      for (const p of this._params) {
        out.push({ name: prefix + p.name.replace(/_\d+$/, ''), tensor: p, trainable: true });
      }
      for (const b of this._buffers) {
        out.push({ name: prefix + b.name.replace(/_\d+$/, ''), tensor: b, trainable: false });
      }
      for (const c of this._children) {
        out = out.concat(c.mod.stateEntries(prefix + c.name + '/'));
      }
      return out;
    }
    // 子类实现 forward(x)
    forward(x) { throw new Error('forward not implemented'); }
  }

  // 顺序容器（对齐 nn.Sequential）
  class Sequential extends Module {
    constructor(list) {
      super();
      this.layers = [];
      (list || []).forEach((m, i) => { this.sub('m' + i, m); this.layers.push(m); });
    }
    add(m) { this.sub('m' + this.layers.length, m); this.layers.push(m); return this; }
    forward(x) {
      let y = x;
      for (const layer of this.layers) y = layer.forward(y);
      return y;
    }
  }

  // 模块列表（对齐 nn.ModuleList：不执行，仅按索引取）
  class ModuleList extends Module {
    constructor(list) {
      super();
      this.list = [];
      (list || []).forEach((m, i) => { this.sub('m' + i, m); this.list.push(m); });
    }
    get length() { return this.list.length; }
    forward(x) { throw new Error('ModuleList 不应被直接调用'); }
  }

  NS.core = { makeDivisible, makeDivisibleFloor, autopad, gcd, zerosInit, Module, Sequential, ModuleList };
})(typeof window !== 'undefined' ? window : globalThis);
