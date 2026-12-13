// block.js —— 对齐 ultralytics/nn/modules/block.py 的结构模块（NHWC）
(function (global) {
  'use strict';
  const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
  if (!TF) throw new Error('block.js 需要全局 tf');
  const NS = global.YOLO26;
  const { Module, Sequential, ModuleList } = NS.core;
  const { Conv, ConvBias, DWConv } = NS.layers;

  // ---------- Bottleneck ----------
  // Bottleneck(c1, c2, shortcut=True, g=1, k=(3,3), e=0.5)
  class Bottleneck extends Module {
    constructor(c1, c2, shortcut, g, k, e) {
      super();
      shortcut = shortcut !== false;
      g = g || 1;
      k = k || [3, 3];
      e = e == null ? 0.5 : e;
      const c_ = Math.floor(c2 * e);
      this.sub('cv1', new Conv(c1, c_, k[0], 1));
      this.sub('cv2', new Conv(c_, c2, k[1], 1, null, g));
      this.add = shortcut && c1 === c2;
    }
    forward(x) {
      const y = this.cv2.forward(this.cv1.forward(x));
      return this.add ? TF.add(x, y) : y;
    }
  }

  // ---------- C2f ----------
  class C2f extends Module {
    constructor(c1, c2, n, shortcut, g, e) {
      super();
      n = n || 1;
      shortcut = shortcut !== false;
      g = g || 1;
      e = e == null ? 0.5 : e;
      this.c = Math.floor(c2 * e);
      this.sub('cv1', new Conv(c1, 2 * this.c, 1, 1));
      this.sub('cv2', new Conv((2 + n) * this.c, c2, 1));
      const blocks = [];
      for (let i = 0; i < n; i++) blocks.push(this.buildBlock(shortcut, g));
      this.sub('m', new ModuleList(blocks));
      this.n = n;
    }
    buildBlock(shortcut, g) {
      return new Bottleneck(this.c, this.c, shortcut, g, [[3, 3], [3, 3]], 1.0);
    }
    forward(x) {
      const parts = TF.split(this.cv1.forward(x), 2, -1); // [a, b]
      const y = [parts[0], parts[1]];
      for (let i = 0; i < this.n; i++) {
        y.push(this.m.list[i].forward(y[y.length - 1]));
      }
      return this.cv2.forward(TF.concat(y, -1));
    }
  }

  // ---------- C3 ----------
  class C3 extends Module {
    constructor(c1, c2, n, shortcut, g, e) {
      super();
      n = n || 1;
      shortcut = shortcut !== false;
      g = g || 1;
      e = e == null ? 0.5 : e;
      const c_ = Math.floor(c2 * e);
      this.sub('cv1', new Conv(c1, c_, 1, 1));
      this.sub('cv2', new Conv(c1, c_, 1, 1));
      this.sub('cv3', new Conv(2 * c_, c2, 1));
      const blocks = [];
      for (let i = 0; i < n; i++) blocks.push(new Bottleneck(c_, c_, shortcut, g, [[1, 1], [3, 3]], 1.0));
      this.sub('m', new Sequential(blocks));
      this.c_ = c_;
    }
    forward(x) {
      return this.cv3.forward(TF.concat([this.m.forward(this.cv1.forward(x)), this.cv2.forward(x)], -1));
    }
  }

  // ---------- C3k（C3 变体：内部 Bottleneck k=(k,k)） ----------
  // 对齐 ultralytics：C3k 在 super() 之后重建 self.m，使用构造参数 k（而非 this.k，
  // 因为 buildBlock 在 super 期间执行时 this.k 尚未赋值，会导致 k 回退为 1）。
  class C3k extends C3 {
    constructor(c1, c2, n, shortcut, g, e, k) {
      super(c1, c2, n, shortcut, g, e);
      k = k == null ? 3 : k;
      const c_ = this.c_;
      const sc = shortcut !== false;
      const gg = g || 1;
      const blocks = [];
      for (let i = 0; i < n; i++) blocks.push(new Bottleneck(c_, c_, sc, gg, [k, k], 1.0));
      this.sub('m', new Sequential(blocks)); // 替换 super 构建的 m
    }
  }

  // ---------- C3k2（C2f 变体，内部为 Bottleneck / C3k / Bottleneck+PSABlock） ----------
  class C3k2 extends C2f {
    constructor(c1, c2, n, c3k, e, attn, g, shortcut) {
      super(c1, c2, n, shortcut, g, e);
      // super 已经按 Bottleneck 构建了 m；按 c3k/attn 重建
      this.c3k = !!c3k;
      this.attn = !!attn;
      const blocks = [];
      for (let i = 0; i < n; i++) {
        const sc = shortcut !== false;
        const gg = g || 1;
        if (this.attn) {
          // ultralytics: Sequential(Bottleneck(c,c,shortcut,g), PSABlock(c, attn_ratio=0.5, num_heads=max(c//64,1)))
          // Bottleneck 采用默认 k=(3,3) 与默认 e=0.5（非 1.0！）
          blocks.push(new Sequential([
            new Bottleneck(this.c, this.c, sc, gg, [[3, 3], [3, 3]], 0.5),
            new PSABlock(this.c, 0.5, Math.max(Math.floor(this.c / 64), 1), true),
          ]));
        } else if (this.c3k) {
          blocks.push(new C3k(this.c, this.c, 2, sc, gg, 0.5, 3));
        } else {
          // Bottleneck(c, c, shortcut, g) —— 默认 e=0.5
          blocks.push(new Bottleneck(this.c, this.c, sc, gg, [[3, 3], [3, 3]], 0.5));
        }
      }
      this.sub('m', new ModuleList(blocks));
    }
  }

  // ---------- SPPF ----------
  function maxPoolSquare(x, k) {
    const p = Math.floor(k / 2);
    const xp = p > 0 ? TF.pad(x, [[0, 0], [p, p], [p, p], [0, 0]]) : x;
    return TF.maxPool(xp, [k, k], [1, 1], 'valid');
  }
  class SPPF extends Module {
    constructor(c1, c2, k, n, shortcut) {
      super();
      k = k || 5;
      n = n == null ? 3 : n;
      const c_ = Math.floor(c1 / 2);
      this.sub('cv1', new Conv(c1, c_, 1, 1, null, 1, 1, false)); // act=False（YOLO26 新版）
      this.sub('cv2', new Conv(c_ * (n + 1), c2, 1, 1));
      this.k = k;
      this.n = n;
      this.add = !!shortcut && c1 === c2;
    }
    forward(x) {
      const y = [this.cv1.forward(x)];
      for (let i = 0; i < this.n; i++) y.push(maxPoolSquare(y[y.length - 1], this.k));
      let out = this.cv2.forward(TF.concat(y, -1));
      return this.add ? TF.add(out, x) : out;
    }
  }

  // ---------- Attention（位置敏感自注意力，对齐 ultralytics） ----------
  class Attention extends Module {
    constructor(dim, num_heads, attn_ratio) {
      super();
      num_heads = num_heads || 8;
      attn_ratio = attn_ratio == null ? 0.5 : attn_ratio;
      this.num_heads = num_heads;
      this.head_dim = Math.floor(dim / num_heads);
      this.key_dim = Math.floor(this.head_dim * attn_ratio);
      this.scale = Math.pow(this.key_dim, -0.5);
      const nh_kd = this.key_dim * num_heads;
      const h = dim + nh_kd * 2;
      this.sub('qkv', new Conv(dim, h, 1, 1, null, 1, 1, false));
      this.sub('proj', new Conv(dim, dim, 1, 1, null, 1, 1, false));
      this.sub('pe', new DWConv(dim, dim, 3, 1, 1, false));
    }
    forward(x) {
      const B = x.shape[0], H = x.shape[1], W = x.shape[2], C = x.shape[3];
      const N = H * W;
      const nh = this.num_heads, kd = this.key_dim, hd = this.head_dim;
      const D = kd * 2 + hd;
      let qkv = this.qkv.forward(x).reshape([B, N, nh, D]).transpose([0, 2, 1, 3]); // [B,nh,N,D]
      const q = qkv.slice([0, 0, 0, 0], [-1, -1, -1, kd]);
      const k = qkv.slice([0, 0, 0, kd], [-1, -1, -1, kd]);
      const v = qkv.slice([0, 0, 0, 2 * kd], [-1, -1, -1, hd]);
      let attn = TF.matMul(TF.mul(q, this.scale), k, false, true); // [B,nh,N,N]
      attn = TF.softmax(attn);
      const vt = v.transpose([0, 1, 3, 2]); // [B,nh,hd,N]
      let out = TF.matMul(vt, attn, false, true); // [B,nh,hd,N]
      out = out.transpose([0, 3, 1, 2]).reshape([B, H, W, C]);
      const vfeat = v.transpose([0, 2, 1, 3]).reshape([B, H, W, C]);
      out = TF.add(out, this.pe.forward(vfeat));
      return this.proj.forward(out);
    }
  }

  // ---------- PSABlock ----------
  class PSABlock extends Module {
    constructor(c, attn_ratio, num_heads, shortcut) {
      super();
      this.sub('attn', new Attention(c, num_heads || 4, attn_ratio == null ? 0.5 : attn_ratio));
      this.sub('ffn', new Sequential([
        new Conv(c, c * 2, 1, 1),
        new Conv(c * 2, c, 1, 1, null, 1, 1, false),
      ]));
      this.add = shortcut !== false;
    }
    forward(x) {
      let y = this.add ? TF.add(x, this.attn.forward(x)) : this.attn.forward(x);
      y = this.add ? TF.add(y, this.ffn.forward(y)) : this.ffn.forward(y);
      return y;
    }
  }

  // ---------- PSA ----------
  class PSA extends Module {
    constructor(c1, c2, e) {
      super();
      if (c1 !== c2) throw new Error('PSA requires c1 == c2');
      e = e == null ? 0.5 : e;
      this.c = Math.floor(c1 * e);
      this.sub('cv1', new Conv(c1, 2 * this.c, 1, 1));
      this.sub('cv2', new Conv(2 * this.c, c1, 1, 1));
      this.sub('attn', new Attention(this.c, Math.max(Math.floor(this.c / 64), 1), 0.5));
      this.sub('ffn', new Sequential([
        new Conv(this.c, this.c * 2, 1, 1),
        new Conv(this.c * 2, this.c, 1, 1, null, 1, 1, false),
      ]));
    }
    forward(x) {
      const ab = TF.split(this.cv1.forward(x), [this.c, this.c], -1);
      let b = TF.add(ab[1], this.attn.forward(ab[1]));
      b = TF.add(b, this.ffn.forward(b));
      return this.cv2.forward(TF.concat([ab[0], b], -1));
    }
  }

  // ---------- C2PSA（堆叠 n 个 PSABlock） ----------
  class C2PSA extends Module {
    constructor(c1, c2, n, e) {
      super();
      if (c1 !== c2) throw new Error('C2PSA requires c1 == c2');
      n = n || 1;
      e = e == null ? 0.5 : e;
      this.c = Math.floor(c1 * e);
      this.sub('cv1', new Conv(c1, 2 * this.c, 1, 1));
      this.sub('cv2', new Conv(2 * this.c, c1, 1, 1));
      const blocks = [];
      for (let i = 0; i < n; i++) blocks.push(new PSABlock(this.c, 0.5, Math.max(Math.floor(this.c / 64), 1), true));
      this.sub('m', new Sequential(blocks));
    }
    forward(x) {
      const ab = TF.split(this.cv1.forward(x), [this.c, this.c], -1);
      const b = this.m.forward(ab[1]);
      return this.cv2.forward(TF.concat([ab[0], b], -1));
    }
  }

  NS.blocks = { Bottleneck, C2f, C3, C3k, C3k2, SPPF, Attention, PSABlock, PSA, C2PSA, maxPoolSquare };
})(typeof window !== 'undefined' ? window : globalThis);
