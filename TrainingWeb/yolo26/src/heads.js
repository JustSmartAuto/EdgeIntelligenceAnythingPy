// heads.js —— YOLO26 分类 / 语义分割头（补全参考工程未实现的任务头）
(function (global) {
  'use strict';
  const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
  if (!TF) throw new Error('heads.js 需要全局 tf');
  const NS = global.YOLO26;
  const { Module } = NS.core;
  const { Conv, ConvBias } = NS.layers;

  // ---------- 全连接层（NHWC 展平后） ----------
  class Linear extends Module {
    constructor(c1, c2) {
      super();
      this.c1 = c1; this.c2 = c2;
      this.addParam('weight', [c1, c2]);
      this.addParam('bias', [c2]);
      TF.tidy(() => {
        const std = Math.sqrt(2 / Math.max(1, c1));
        this.weight.assign(TF.randomNormal([c1, c2], 0, std, 'float32'));
        this.bias.assign(TF.zeros([c2]));
      });
    }
    forward(x) {
      return TF.add(TF.matMul(x, this.weight), this.bias);
    }
  }

  // ---------- Classify（对齐 ultralytics Classify） ----------
  class Classify extends Module {
    constructor(c1, c2, k, s, p, g) {
      super();
      const c_ = 1280;
      this.sub('conv', new Conv(c1, c_, k == null ? 1 : k, s == null ? 1 : s, p, g));
      this.sub('linear', new Linear(c_, c2));
      this.nc = c2;
    }
    forward(x) {
      let y = this.conv.forward(x);
      y = TF.mean(y, [1, 2]);            // [B,C]
      if (this.training) y = TF.dropout(y, 0.1); // 与 ultralytics p=0.0 不同，这里给一个轻量正则
      return this.linear.forward(y);      // logits [B,nc]
    }
  }

  // ---------- SemanticSegment（对齐 ultralytics SemanticSegment 主分支） ----------
  class SemanticSegment extends Module {
    constructor(nc, ch) {
      super();
      this.nc = nc;
      this.ch = ch || [];
      const cMid = this.ch[0] || 256;
      this.sub('classifier', new NS.core.Sequential([
        new Conv(cMid, cMid, 3, 1),
        new ConvBias(cMid, nc, 1, 1),
      ]));
      this.stride = new Array(this.ch.length).fill(8);
    }
    forward(x) {
      return this.classifier.forward(x[0]); // logits [B,H/8,W/8,nc]
    }
  }

  NS.head = NS.head || {};
  NS.head.Linear = Linear;
  NS.head.Classify = Classify;
  NS.head.SemanticSegment = SemanticSegment;
})(typeof window !== 'undefined' ? window : globalThis);
