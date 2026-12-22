// PatchCore 主流程（UMD）
// 对齐原工程 src/patchcore/patchcore.py + common.py：
//   embed   : backbone(layer2/layer3) -> 3x3 unfold -> 双线性对齐到 layer2 网格
//             -> MeanMapper(adaptive_avg_pool1d 到 pretrain_dim, 每层一个)
//             -> 拼层 -> Aggregator(adaptive_avg_pool1d 到 target_dim)
//   fit     : 全部训练 patch 特征 -> coreset 采样 -> memory bank
//   predict : 每个 patch 到 bank 的 k 近邻（FAISS 语义：平方 L2）均值
//             -> 图像分数 = patch 分数最大值
//             -> 异常图 = 双线性放大到输入尺寸 + 高斯平滑（sigma=4）
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('patchcore.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

const PC = global.PatchCore || (global.PatchCore = {});
const ops = PC.ops || (PC.ops = require('./ops'));
PC.weights = PC.weights || require('./weights');
PC.backbone = PC.backbone || require('./backbone');
PC.sampler = PC.sampler || require('./sampler');
if (!PC.patchify) require('./patchmaker');

const DEFAULTS = {
  layers: ['layer2', 'layer3'],
  patchsize: 3,
  patchstride: 1,
  pretrainEmbedDim: 1024,
  targetEmbedDim: 1024,
  anomalyScoreNumNN: 1,
  smoothing: 4,
  sampler: { method: 'approx_greedy', percentage: 0.1, projectionDim: 128, startingPoints: 10, seed: 0 },
};

class PatchCore {
  constructor(store, params = {}) {
    this.store = store; // {spec, tensors}
    const p = Object.assign({}, DEFAULTS, params);
    this.params = p;
    this.bank = null; // tf.Tensor [M, targetEmbedDim]
    this.bankSource = null;
  }

  // ---------------- 特征嵌入 ----------------
  embed(images) {
    const layers = this.params.layers;
    const outs = PC.backbone.forward(this.store, images, layers);
    return TF.tidy(() => {
      const maps = layers.map((name) => {
        const f = outs[name];
        if (!f) throw new Error(`主干未输出 ${name}`);
        return PC.patchify(f, this.params.patchsize); // [B,h,w,C*k*k]
      });
      // forward 的返回值在 tidy 外创建，批量建库/推理时必须显式释放。
      Object.keys(outs).forEach((name) => outs[name].dispose());
      const [B, refH, refW] = maps[0].shape;
      const aligned = maps.map((m) => {
        const [bb, h, w, c] = m.shape;
        if (h === refH && w === refW) return m;
        // 与 torch 一致：把 [B*C*k*k, h, w] 的双线性插值等价为逐通道空间插值
        return ops.bilinearResize(m, refH, refW);
      });
      const perLayer = aligned.map((m) => {
        const [bb, h, w, c] = m.shape;
        return ops.adaptiveAvgPool1d(m.reshape([bb * h * w, c]), this.params.pretrainEmbedDim);
      });
      const stacked = TF.stack(perLayer, 1); // [N, L, pretrainDim]
      const [N, L, D] = stacked.shape;
      const features = ops.adaptiveAvgPool1d(
        stacked.reshape([N, L * D]), this.params.targetEmbedDim);
      return { features, grid: [refH, refW] };
    });
  }

  // ---------------- 建库 ----------------
  // batches: 生成器，逐批产出 [1,H,W,3] 归一化图像张量
  fitFromEmbeddings(embeddingList) {
    const all = TF.tidy(() => TF.concat(embeddingList, 0)); // [N, D]
    const sampled = PC.sampler.run(
      this.params.sampler.method, all, Object.assign({}, this.params.sampler));
    if (this.bank) this.bank.dispose();
    this.bank = sampled;
    return { totalPatches: all.shape[0], bankSize: sampled.shape[0] };
  }

  setBank(tensor) {
    if (this.bank) this.bank.dispose();
    this.bank = tensor;
  }

  // ---------------- 推理 ----------------
  predict(image, opts = {}) {
    if (!this.bank) throw new Error('memory bank 为空，请先 fit 或加载模型');
    const [B, H, W] = image.shape;
    const { features, grid } = this.embed(image);
    const { distances } = ops.nearestNeighbours(features, this.bank, this.params.anomalyScoreNumNN);
    features.dispose();

    const k = this.params.anomalyScoreNumNN;
    const n = distances.length / k;
    const patchScores = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < k; j++) s += distances[i * k + j];
      patchScores[i] = s / k;
    }
    let score = -Infinity;
    for (let i = 0; i < n; i++) if (patchScores[i] > score) score = patchScores[i];

    const perImage = grid[0] * grid[1];
    const scores = [];
    for (let b = 0; b < B; b++) {
      let s = -Infinity;
      for (let i = b * perImage; i < (b + 1) * perImage; i++) if (patchScores[i] > s) s = patchScores[i];
      scores.push(s);
    }

    const mask = TF.tidy(() => {
      const map = TF.tensor4d(patchScores, [B, grid[0], grid[1], 1]);
      const up = ops.bilinearResize(map, H, W); // F.interpolate(..., size=input_shape[-2:])
      return ops.gaussianFilter2d(up.reshape([B, H, W]), this.params.smoothing);
    });

    return {
      scores,
      score,
      patchScores,
      grid,
      mask, // tf.Tensor [B,H,W]，调用方负责 dispose
    };
  }

  // ---------------- 序列化 ----------------
  describe() {
    return {
      format: 'patchcore-tfjs.model.v1',
      backbone: this.store.manifest && this.store.manifest.name ? this.store.manifest.name : 'custom',
      params: this.params,
      bankSize: this.bank ? this.bank.shape[0] : 0,
      featureDim: this.bank ? this.bank.shape[1] : 0,
    };
  }
}

PatchCore.DEFAULTS = DEFAULTS;
PC.PatchCore = PatchCore;
})(typeof window !== 'undefined' ? window : globalThis);
