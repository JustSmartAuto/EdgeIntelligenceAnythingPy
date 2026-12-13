// ops.js —— 基础算子与原始层（NHWC 布局）
// 与 PyTorch 的差异：TF.js conv 走 NHWC、核为 HWIO；显式对称补边后 valid 卷积以对齐 PyTorch。
(function (global) {
  'use strict';
  const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
  if (!TF) throw new Error('ops.js 需要全局 tf');
  const NS = global.YOLO26;
  const { Module, Sequential, autopad, gcd } = NS.core;

  const BN_EPS = 1e-5; // 对齐 nn.BatchNorm2d 默认 eps

  // ---------- 底层张量运算 ----------
  // pad 可为数字（四边相同）或 [ph, pw]；显式对称补边后 valid 卷积，
  // 避免 TF.js 'same' 在 stride=2 时的非对称补边。
  function applyPad(x, pad) {
    if (!pad) return x;
    const ph = Array.isArray(pad) ? pad[0] : pad;
    const pw = Array.isArray(pad) ? pad[1] : pad;
    if (ph === 0 && pw === 0) return x;
    return TF.pad(x, [[0, 0], [ph, ph], [pw, pw], [0, 0]]);
  }
  function conv2d(x, w, stride, pad) {
    return TF.conv2d(applyPad(x, pad), w, [stride, stride], 'valid');
  }
  function depthwiseConv2d(x, w, stride, pad) {
    return TF.depthwiseConv2d(applyPad(x, pad), w, [stride, stride], 'valid');
  }
  function normK(k) { return Array.isArray(k) ? [k[0], k[1]] : [k, k]; }

  // x: NHWC；mean/var/gamma/beta: [C]
  function batchNorm(x, mean, variance, gamma, beta, eps) {
    return TF.batchNorm(x, mean, variance, beta, gamma, eps || BN_EPS);
  }

  // ---------- 激活 ----------
  function silu(x) { return TF.silu(x); }
  function identity(x) { return x; }

  // ---------- 初始化 ----------
  // 结构验证时可用 0 初始化；训练必须打破对称性，采用 He 正态 / BN 仿射单位初始化。
  function heNormal(shape, gain) {
    const k = shape.length >= 2 ? shape[0] * shape[1] * (shape[2] || 1) : shape[0];
    const std = Math.sqrt(2 / Math.max(1, k)) * (gain || 1);
    return TF.randomNormal(shape, 0, std, 'float32');
  }
  function constant(shape, value) {
    return TF.fill(shape, value);
  }
  function initConv(m, outCh) {
    TF.tidy(function () {
      m.weight.assign(heNormal(m.weight.shape, 1));
      m.gamma.assign(constant([outCh], 1));
      m.beta.assign(constant([outCh], 0));
      m.runningMean.assign(constant([outCh], 0));
      m.runningVar.assign(constant([outCh], 1));
    });
  }
  function initConvBias(m) {
    TF.tidy(function () {
      m.weight.assign(heNormal(m.weight.shape, 1));
      m.bias.assign(constant([m.bias.shape[0]], 0));
    });
  }

  // ---------- Conv（conv + bn + act，bias=False） ----------
  // 签名对齐 ultralytics Conv(c1, c2, k=1, s=1, p=None, g=1, d=1, act=True)
  class Conv extends Module {
    constructor(c1, c2, k, s, p, g, d, act) {
      super();
      k = k == null ? 1 : k; s = s == null ? 1 : s; g = g == null ? 1 : g; d = d == null ? 1 : d;
      const kk = normK(k);
      this.c1 = c1; this.c2 = c2; this.kh = kk[0]; this.kw = kk[1]; this.s = s; this.g = g; this.d = d;
      this.pad = autopad(k, p, d);
      this.actFn = act === true ? silu : (act === false || act == null ? identity : act);
      const inG = c1 / g;
      // g==1: [kH,kW,in,out]；depthwise(g>1): [kH,kW,in=g,mult=out/g]
      const wShape = g > 1 ? [this.kh, this.kw, g, c2 / g] : [this.kh, this.kw, inG, c2];
      this.isDW = g > 1;
      this.addParam('weight', wShape);
      // BN: gamma(weight) / beta(bias) 可训练；running_mean/var 为 buffer（不计参数量）
      this.addParam('gamma', [c2]);
      this.addParam('beta', [c2]);
      this.addBuffer('runningMean', TF.zeros([c2]));
      this.addBuffer('runningVar', TF.ones([c2]));
      initConv(this, c2);
    }
    forward(x) {
      let y;
      if (this.g > 1) y = depthwiseConv2d(x, this.weight, this.s, this.pad);
      else y = conv2d(x, this.weight, this.s, this.pad);
      if (this.training) {
        // 训练态使用当前 batch 统计，并按 0.1 动量更新 running 统计
        const stat = TF.moments(y, [0, 1, 2]);
        const mean = stat.mean, variance = stat.variance;
        const gm = this.gamma.reshape([1, 1, 1, -1]);
        const bt = this.beta.reshape([1, 1, 1, -1]);
        y = y.sub(mean.reshape([1, 1, 1, -1]))
          .div(variance.add(BN_EPS).sqrt().reshape([1, 1, 1, -1]))
          .mul(gm).add(bt);
        this.runningMean.assign(this.runningMean.mul(0.9).add(mean.mul(0.1)));
        this.runningVar.assign(this.runningVar.mul(0.9).add(variance.mul(0.1)));
      } else {
        y = batchNorm(y, this.runningMean, this.runningVar, this.gamma, this.beta);
      }
      return this.actFn(y);
    }
  }

  // 带 bias 的纯卷积（检测头末端 nn.Conv2d 有 bias，无 BN）
  class ConvBias extends Module {
    constructor(c1, c2, k, s, p, g) {
      super();
      k = k == null ? 1 : k; s = s == null ? 1 : s; g = g == null ? 1 : g;
      const kk = normK(k);
      this.c1 = c1; this.c2 = c2; this.kh = kk[0]; this.kw = kk[1]; this.s = s; this.g = g;
      this.pad = autopad(k, p);
      const inG = c1 / g;
      const wShape = g > 1 ? [this.kh, this.kw, g, c2 / g] : [this.kh, this.kw, inG, c2];
      this.isDW = g > 1;
      this.addParam('weight', wShape);
      this.addParam('bias', [c2]);
      initConvBias(this);
    }
    forward(x) {
      let y;
      if (this.isDW) y = depthwiseConv2d(x, this.weight, this.s, this.pad);
      else y = conv2d(x, this.weight, this.s, this.pad);
      return TF.add(y, this.bias);
    }
  }

  // DWConv：groups = gcd(c1, c2)（对齐 ultralytics）
  class DWConv extends Conv {
    constructor(c1, c2, k, s, d, act) {
      super(c1, c2, k, s, null, gcd(c1, c2), d, act);
    }
  }

  // Concat：沿通道维（NHWC 最后一维）拼接
  class Concat extends Module {
    constructor(dimension) {
      super();
      this.d = dimension == null ? 1 : dimension; // 原 PyTorch dim=1（通道），NHWC → 最后一维
    }
    forward(xs) {
      // NHWC 通道即最后一维，故忽略 d 始终沿 axis=-1（与 yolo 配置一致）
      return TF.concat(xs, -1);
    }
  }

  // Upsample：nn.Upsample(None, 2, 'nearest') → scale_factor=2 nearest
  class Upsample extends Module {
    constructor(scale, mode) {
      super();
      this.scale = scale || 2;
      this.mode = mode || 'nearest';
    }
    forward(x) {
      const shape = x.shape;
      const h = shape[1] * this.scale;
      const w = shape[2] * this.scale;
      return TF.image.resizeNearestNeighbor(x, [h, w]);
    }
  }

  NS.ops = { conv2d, depthwiseConv2d, batchNorm, silu, identity, BN_EPS };
  NS.layers = { Conv, ConvBias, DWConv, Concat, Upsample };
})(typeof window !== 'undefined' ? window : globalThis);
