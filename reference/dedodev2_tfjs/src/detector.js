/*
 * detector.js —— DeDoDe v2 检测器网络（编解码 U-Net 结构）
 *
 * 对应参考实现的 Detector:
 *   enc1: block(3   -> base)     @ 1/1
 *   enc2: block(base-> base*2)   @ 1/2
 *   enc3: block(base*2 -> base*4)@ 1/4
 *   up2 : ConvTranspose2d(base*4 -> base*2, 2, 2)
 *   dec2: block(base*4 -> base*2)  (cat[up2(e3), e2])
 *   up1 : ConvTranspose2d(base*2 -> base, 2, 2)
 *   dec1: block(base*2 -> base)    (cat[up1(d2), e1])
 *   head: Conv2d(base -> 1, 1)     → 与输入同分辨率的关键点 logit 图
 *
 * block = [Conv3x3 + GroupNorm(8) + ReLU] × 2
 *
 * 说明: 官方 DeDoDe 用 DINOv2 ViT 作为 encoder + 卷积 decoder；本实现遵循文档给出的
 * 原理级网络（U-Net 编解码），保持「编码器 / 解码器分组学习率」这一关键训练设定。
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.DeDoDeTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.DeDoDeTFJS = api;
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this), function (tf, api) {
  'use strict';

  var groupNorm = api.groupNorm;

  function _randn(shape, std, name) {
    var t = tf.randomNormal(shape, 0, std);
    var v = tf.variable(t, true, name);
    t.dispose();
    return v;
  }

  function _zeros(shape, name) {
    var t = tf.zeros(shape);
    var v = tf.variable(t, true, name);
    t.dispose();
    return v;
  }

  function _ones(shape, name) {
    var t = tf.ones(shape);
    var v = tf.variable(t, true, name);
    t.dispose();
    return v;
  }

  /**
   * 变量名需全局唯一（tf.variable 禁止重名，tf.variableGrads 以变量名索引梯度），
   * 因此加全局序号前缀，并把非字母数字替换为下划线。
   */
  var _varSeq = 0;
  function _vname(s) {
    return 'v' + (++_varSeq) + '_' + s.replace(/[^A-Za-z0-9_]/g, '_');
  }

  /** 带仿射参数的 GroupNorm 层 */
  function GnLayer(name, C, groups) {
    this.name = name;
    this.groups = groups || 8;
    this.gamma = _ones([C], _vname(name + '/gamma'));
    this.beta = _zeros([C], _vname(name + '/beta'));
  }
  GnLayer.prototype.apply = function (x) {
    var n = groupNorm(x, this.groups);
    return n.mul(this.gamma).add(this.beta);
  };
  GnLayer.prototype.params = function () {
    return [
      { name: this.name + '/gamma', variable: this.gamma },
      { name: this.name + '/beta', variable: this.beta }
    ];
  };

  /** 3×3 卷积（same）+ bias */
  function ConvLayer(name, ci, co, k) {
    k = k || 3;
    this.name = name;
    this.k = k;
    var fanIn = k * k * ci;
    var fanOut = k * k * co;
    var std = Math.sqrt(2 / (fanIn + fanOut)); // Glorot
    this.w = _randn([k, k, ci, co], std, _vname(name + '/w'));
    this.b = _zeros([co], _vname(name + '/b'));
  }
  ConvLayer.prototype.apply = function (x) {
    return tf.conv2d(x, this.w, 1, 'same').add(this.b);
  };
  ConvLayer.prototype.params = function () {
    return [
      { name: this.name + '/w', variable: this.w },
      { name: this.name + '/b', variable: this.b }
    ];
  };

  /** 转置卷积（×2 上采样） */
  function ConvTLayer(name, ci, co, k) {
    k = k || 2;
    this.name = name;
    this.k = k;
    this.ci = ci;
    this.co = co;
    // tfjs conv2dTranspose 的 filter 布局为 [kh, kw, outC, inC]
    var fanIn = k * k * ci;
    var fanOut = k * k * co;
    var std = Math.sqrt(2 / (fanIn + fanOut));
    this.w = _randn([k, k, co, ci], std, _vname(name + '/w'));
    this.b = _zeros([co], _vname(name + '/b'));
  }
  ConvTLayer.prototype.apply = function (x) {
    var B = x.shape[0], H = x.shape[1], W = x.shape[2];
    var y = tf.conv2dTranspose(x, this.w, [B, H * this.k, W * this.k, this.co], [this.k, this.k], 'same');
    return y.add(this.b);
  };
  ConvTLayer.prototype.params = function () {
    return [
      { name: this.name + '/w', variable: this.w },
      { name: this.name + '/b', variable: this.b }
    ];
  };

  /** block = [Conv+GN+ReLU] × 2 */
  function Block(name, ci, co, groups) {
    this.name = name;
    this.conv1 = new ConvLayer(name + '.conv1', ci, co, 3);
    this.gn1 = new GnLayer(name + '.gn1', co, groups);
    this.conv2 = new ConvLayer(name + '.conv2', co, co, 3);
    this.gn2 = new GnLayer(name + '.gn2', co, groups);
  }
  Block.prototype.apply = function (x) {
    var y = this.conv1.apply(x);
    y = this.gn1.apply(y);
    y = tf.relu(y);
    y = this.conv2.apply(y);
    y = this.gn2.apply(y);
    return tf.relu(y);
  };
  Block.prototype.params = function () {
    return [].concat(this.conv1.params(), this.gn1.params(), this.conv2.params(), this.gn2.params());
  };

  /**
   * @param {object} opts { inCh=3, base=32, groups=8 }
   */
  function Detector(opts) {
    opts = opts || {};
    this.inCh = opts.inCh || 3;
    this.base = opts.base || 32;
    var base = this.base;
    var g = opts.groups || 8;

    this.enc1 = new Block('enc1', this.inCh, base, g);
    this.enc2 = new Block('enc2', base, base * 2, g);
    this.enc3 = new Block('enc3', base * 2, base * 4, g);
    this.up2 = new ConvTLayer('up2', base * 4, base * 2, 2);
    this.dec2 = new Block('dec2', base * 4, base * 2, g);
    this.up1 = new ConvTLayer('up1', base * 2, base, 2);
    this.dec1 = new Block('dec1', base * 2, base, g);
    this.head = new ConvLayer('head', base, 1, 1);
  }

  /** 前向：输入 [B,H,W,3]，输出 [B,H,W,1] logit */
  Detector.prototype.forward = function (x) {
    var e1 = this.enc1.apply(x);                                    // 1/1
    var e2 = this.enc2.apply(tf.maxPool(e1, 2, 2, 'valid'));         // 1/2
    var e3 = this.enc3.apply(tf.maxPool(e2, 2, 2, 'valid'));         // 1/4
    var d2 = this.dec2.apply(tf.concat([this.up2.apply(e3), e2], 3));
    var d1 = this.dec1.apply(tf.concat([this.up1.apply(d2), e1], 3));
    return this.head.apply(d1);
  };

  /** 所有变量（encoder 组 + decoder 组） */
  Detector.prototype.params = function () {
    return [].concat(
      this.enc1.params(), this.enc2.params(), this.enc3.params(),
      this.up2.params(), this.dec2.params(), this.up1.params(), this.dec1.params(),
      this.head.params()
    );
  };
  Detector.prototype.variables = function () {
    return this.params().map(function (p) { return p.variable; });
  };
  /** 编码器（对应论文 encoder lr = 2e-5） */
  Detector.prototype.encoderParams = function () {
    return [].concat(this.enc1.params(), this.enc2.params(), this.enc3.params());
  };
  /** 解码器（对应论文 decoder lr = 1e-4） */
  Detector.prototype.decoderParams = function () {
    return [].concat(this.up2.params(), this.dec2.params(), this.up1.params(),
      this.dec1.params(), this.head.params());
  };

  /** 序列化为纯 JSON（可直接写文件 / localStorage） */
  Detector.prototype.toJSON = function () {
    var out = { inCh: this.inCh, base: this.base, weights: {} };
    this.params().forEach(function (p) {
      out.weights[p.name] = {
        shape: p.variable.shape,
        data: Array.prototype.slice.call(p.variable.dataSync())
      };
    });
    return out;
  };

  /** 从 toJSON 的结果恢复 */
  Detector.prototype.loadJSON = function (obj) {
    var map = {};
    this.params().forEach(function (p) { map[p.name] = p; });
    Object.keys(obj.weights).forEach(function (name) {
      var rec = obj.weights[name];
      if (!map[name]) return;
      var t = tf.tensor(rec.data, rec.shape);
      map[name].variable.assign(t);
      t.dispose();
    });
    return this;
  };

  /** 建一个与 obj 结构一致的检测器并载入权重 */
  Detector.fromJSON = function (obj) {
    var m = new Detector({ inCh: obj.inCh, base: obj.base });
    return m.loadJSON(obj);
  };

  api.Detector = Detector;

  return api;
});
