/* ViT 分类模型（移植自 reference/vit-mnist-tfjs）
 * 结构：InputNormalize -> PatchEmbed(Conv k=s=patch) -> CLS+位置编码 -> N×TransformerBlock
 *       -> LayerNorm -> SliceCls -> Linear(embedDim -> classes)
 * 训练：AdamW(decoupled weight decay) + CosineAnnealingLR + label smoothing + 全局梯度裁剪
 * 与现有 TrainingWeb 的数据/指标/导出链路对接：输入 [B,S,S,3] 0..1（RGB）。
 */
(function () {
  "use strict";
  if (!window.tf) throw new Error("model-vit.js 需要先加载 tf.min.js");
  var TF = window.tf;

  // 截断正态初始化（对齐 PyTorch trunc_normal_，截断 ±2σ）
  function truncNormalTensor(shape, std, seed) {
    var n = shape.reduce(function (a, b) { return a * b; }, 1);
    var vals = new Float32Array(n);
    var s = (seed >>> 0) || 1;
    function rng() {
      s ^= s << 13; s >>>= 0;
      s ^= s >> 17;
      s ^= s << 5; s >>>= 0;
      return s / 4294967296;
    }
    var i = 0;
    while (i < n) {
      var u1 = Math.max(rng(), 1e-9), u2 = rng();
      var z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      if (z < -2 || z > 2) continue;
      vals[i++] = z * std;
    }
    return TF.tensor(vals, shape, "float32");
  }

  // (x - mean) / std 常量归一化（无权重）
  class InputNormalize extends TF.layers.Layer {
    constructor(args) {
      args = args || {};
      super(args);
      this.mean = args.mean == null ? 0.5 : args.mean;
      this.std = args.std == null ? 0.5 : args.std;
    }
    call(inputs) {
      var self = this;
      return TF.tidy(function () {
        var x = Array.isArray(inputs) ? inputs[0] : inputs;
        return x.sub(self.mean).div(self.std);
      });
    }
    computeOutputShape(inputShape) { return inputShape; }
    getConfig() {
      var base = super.getConfig();
      return Object.assign({}, base, { mean: this.mean, std: this.std });
    }
    static get className() { return "InputNormalize"; }
  }
  TF.serialization.registerClass(InputNormalize);

  // Patch Embedding：NHWC 卷积，kernel=stride=patchSize
  class PatchEmbed extends TF.layers.Layer {
    constructor(args) {
      args = args || {};
      super(args);
      this.imgSize = args.imgSize == null ? 160 : args.imgSize;
      this.patchSize = args.patchSize == null ? 16 : args.patchSize;
      this.inChans = args.inChans == null ? 3 : args.inChans;
      this.embedDim = args.embedDim == null ? 96 : args.embedDim;
      this.numPatches = Math.pow(this.imgSize / this.patchSize, 2);
      if (this.imgSize % this.patchSize !== 0) throw new Error("输入尺寸必须能被 Patch 大小整除");
    }
    build() {
      var k = this.patchSize;
      this.kernel = this.addWeight("kernel", [k, k, this.inChans, this.embedDim], "float32", TF.initializers.glorotUniform());
      this.bias = this.addWeight("bias", [this.embedDim], "float32", TF.initializers.zeros());
      this.built = true;
    }
    call(inputs) {
      var self = this;
      return TF.tidy(function () {
        var x = Array.isArray(inputs) ? inputs[0] : inputs;
        var y = TF.conv2d(x, self.kernel.read(), self.patchSize, "same", "NHWC");
        var b = y.shape[0], h = y.shape[1], w = y.shape[2], c = y.shape[3];
        return TF.add(y, self.bias.read()).reshape([b, h * w, c]);
      });
    }
    computeOutputShape(inputShape) {
      return [inputShape[0], this.numPatches, this.embedDim];
    }
    getConfig() {
      var base = super.getConfig();
      return Object.assign({}, base, { imgSize: this.imgSize, patchSize: this.patchSize, inChans: this.inChans, embedDim: this.embedDim });
    }
    static get className() { return "PatchEmbed"; }
  }
  TF.serialization.registerClass(PatchEmbed);

  // 拼接 CLS token + 可学习位置编码 + Dropout
  class AddClsPos extends TF.layers.Layer {
    constructor(args) {
      args = args || {};
      super(args);
      this.numPatches = args.numPatches == null ? 100 : args.numPatches;
      this.embedDim = args.embedDim == null ? 96 : args.embedDim;
      this.dropoutRate = args.dropoutRate == null ? 0.1 : args.dropoutRate;
      this.seed = args.seed == null ? 11 : args.seed;
    }
    build() {
      var clsInit = truncNormalTensor([1, 1, this.embedDim], 0.02, this.seed * 1000 + 1);
      var posInit = truncNormalTensor([1, this.numPatches + 1, this.embedDim], 0.02, this.seed * 1000 + 2);
      this.clsToken = this.addWeight("cls_token", [1, 1, this.embedDim], "float32", TF.initializers.zeros());
      this.posEmbed = this.addWeight("pos_embed", [1, this.numPatches + 1, this.embedDim], "float32", TF.initializers.zeros());
      this.clsToken.write(clsInit);
      this.posEmbed.write(posInit);
      clsInit.dispose();
      posInit.dispose();
      this.drop = TF.layers.dropout({ rate: this.dropoutRate, name: this.name + "/pos_drop" });
      this.built = true;
    }
    call(inputs, kwargs) {
      var self = this;
      return TF.tidy(function () {
        var x = Array.isArray(inputs) ? inputs[0] : inputs;
        var b = x.shape[0];
        var cls = self.clsToken.read().tile([b, 1, 1]);
        var joined = TF.concat([cls, x], 1).add(self.posEmbed.read());
        return self.drop.apply(joined, kwargs);
      });
    }
    computeOutputShape(inputShape) {
      return [inputShape[0], this.numPatches + 1, this.embedDim];
    }
    getConfig() {
      var base = super.getConfig();
      return Object.assign({}, base, { numPatches: this.numPatches, embedDim: this.embedDim, dropoutRate: this.dropoutRate, seed: this.seed });
    }
    static get className() { return "AddClsPos"; }
  }
  TF.serialization.registerClass(AddClsPos);

  // 取 CLS 位置输出
  class SliceCls extends TF.layers.Layer {
    constructor(args) { super(args || {}); }
    call(inputs) {
      return TF.tidy(function () {
        var x = Array.isArray(inputs) ? inputs[0] : inputs;
        return x.slice([0, 0, 0], [x.shape[0], 1, x.shape[2]]).reshape([x.shape[0], x.shape[2]]);
      });
    }
    computeOutputShape(inputShape) { return [inputShape[0], inputShape[2]]; }
    getConfig() { return super.getConfig(); }
    static get className() { return "SliceCls"; }
  }
  TF.serialization.registerClass(SliceCls);

  // 多头自注意力（qkv 合并投影，对齐 PyTorch in_proj_weight 布局）
  class MultiHeadSelfAttention extends TF.layers.Layer {
    constructor(args) {
      args = args || {};
      super(args);
      this.embedDim = args.embedDim == null ? 96 : args.embedDim;
      this.numHeads = args.numHeads == null ? 4 : args.numHeads;
      this.dropoutRate = args.dropoutRate == null ? 0.1 : args.dropoutRate;
      if (this.embedDim % this.numHeads !== 0) throw new Error("嵌入维度必须能被注意力头数整除");
      this.headDim = this.embedDim / this.numHeads;
    }
    build() {
      var d = this.embedDim;
      this.inProjWeight = this.addWeight("in_proj_weight", [3 * d, d], "float32", TF.initializers.glorotUniform());
      this.inProjBias = this.addWeight("in_proj_bias", [3 * d], "float32", TF.initializers.zeros());
      this.outProjWeight = this.addWeight("out_proj_weight", [d, d], "float32", TF.initializers.glorotUniform());
      this.outProjBias = this.addWeight("out_proj_bias", [d], "float32", TF.initializers.zeros());
      this.drop = TF.layers.dropout({ rate: this.dropoutRate });
      this.built = true;
    }
    call(inputs, kwargs) {
      var self = this;
      return TF.tidy(function () {
        var x = Array.isArray(inputs) ? inputs[0] : inputs;
        var training = kwargs && kwargs.training === true;
        var b = x.shape[0], t = x.shape[1], d = x.shape[2];
        var h = self.numHeads, hd = self.headDim;
        var x2d = x.reshape([b * t, d]);
        var qkv = TF.matMul(x2d, self.inProjWeight.read(), false, true).add(self.inProjBias.read());
        var q = qkv.slice([0, 0], [b * t, d]).reshape([b, t, d]);
        var k = qkv.slice([0, d], [b * t, d]).reshape([b, t, d]);
        var v = qkv.slice([0, 2 * d], [b * t, d]).reshape([b, t, d]);
        function split(t2) { return t2.reshape([b, t, h, hd]).transpose([0, 2, 1, 3]); }
        var qh = split(q), kh = split(k), vh = split(v);
        var scores = TF.matMul(qh, kh, false, true).mul(1 / Math.sqrt(hd));
        var weights = TF.softmax(scores, 3);
        var dropped = training ? self.drop.apply(weights, kwargs) : weights;
        var ctx = TF.matMul(dropped, vh);
        var merged = ctx.transpose([0, 2, 1, 3]).reshape([b * t, d]);
        return TF.matMul(merged, self.outProjWeight.read(), false, true).add(self.outProjBias.read()).reshape([b, t, d]);
      });
    }
    computeOutputShape(inputShape) { return inputShape; }
    getConfig() {
      var base = super.getConfig();
      return Object.assign({}, base, { embedDim: this.embedDim, numHeads: this.numHeads, dropoutRate: this.dropoutRate });
    }
    static get className() { return "MultiHeadSelfAttention"; }
  }
  TF.serialization.registerClass(MultiHeadSelfAttention);

  // Pre-LN Transformer Block
  function transformerBlock(x, i, cfg) {
    var d = cfg.embedDim, dropout = cfg.dropout;
    var hidden = Math.floor(d * cfg.mlpRatio);
    var xn = TF.layers.layerNormalization({ epsilon: 1e-6, name: "blocks_" + i + "/norm1" }).apply(x);
    var attn = new MultiHeadSelfAttention({ embedDim: d, numHeads: cfg.numHeads, dropoutRate: dropout, name: "blocks_" + i + "/attn" }).apply(xn);
    var h = TF.layers.add({ name: "blocks_" + i + "/add1" }).apply([x, attn]);
    var hn = TF.layers.layerNormalization({ epsilon: 1e-6, name: "blocks_" + i + "/norm2" }).apply(h);
    var g = TF.layers.activation({ activation: "gelu", name: "blocks_" + i + "/mlp_act" })
      .apply(TF.layers.dense({ units: hidden, useBias: true, name: "blocks_" + i + "/mlp_fc1" }).apply(hn));
    var dr = TF.layers.dropout({ rate: dropout, name: "blocks_" + i + "/mlp_drop1" }).apply(g);
    var fc2 = TF.layers.dense({ units: d, useBias: true, name: "blocks_" + i + "/mlp_fc2" }).apply(dr);
    var out = TF.layers.dropout({ rate: dropout, name: "blocks_" + i + "/mlp_drop2" }).apply(fc2);
    return TF.layers.add({ name: "blocks_" + i + "/add2" }).apply([h, out]);
  }

  function buildViT(cfg) {
    cfg = cfg || {};
    var m = {
      imgSize: cfg.imgSize == null ? 160 : cfg.imgSize,
      patchSize: cfg.patchSize == null ? 16 : cfg.patchSize,
      inChans: cfg.inChans == null ? 3 : cfg.inChans,
      numClasses: cfg.numClasses == null ? 2 : cfg.numClasses,
      embedDim: cfg.embedDim == null ? 96 : cfg.embedDim,
      depth: cfg.depth == null ? 6 : cfg.depth,
      numHeads: cfg.numHeads == null ? 4 : cfg.numHeads,
      mlpRatio: cfg.mlpRatio == null ? 4.0 : cfg.mlpRatio,
      dropout: cfg.dropout == null ? 0.1 : cfg.dropout
    };
    if (m.embedDim % m.numHeads !== 0) throw new Error("嵌入维度（" + m.embedDim + "）必须能被注意力头数（" + m.numHeads + "）整除");
    if (m.imgSize % m.patchSize !== 0) throw new Error("输入尺寸（" + m.imgSize + "）必须能被 Patch 大小（" + m.patchSize + "）整除");
    var numPatches = Math.pow(m.imgSize / m.patchSize, 2);

    var input = TF.input({ shape: [m.imgSize, m.imgSize, m.inChans], name: "input", dtype: "float32" });
    var normed = new InputNormalize({ mean: cfg.mean == null ? 0.5 : cfg.mean, std: cfg.std == null ? 0.5 : cfg.std, name: "input_norm" }).apply(input);
    var embed = new PatchEmbed({ imgSize: m.imgSize, patchSize: m.patchSize, inChans: m.inChans, embedDim: m.embedDim, name: "patch_embed" }).apply(normed);
    var x = new AddClsPos({ numPatches: numPatches, embedDim: m.embedDim, dropoutRate: m.dropout, seed: cfg.seed || 11, name: "cls_pos" }).apply(embed);
    for (var i = 0; i < m.depth; i++) x = transformerBlock(x, i, m);
    x = TF.layers.layerNormalization({ epsilon: 1e-6, name: "norm" }).apply(x);
    var cls = new SliceCls({ name: "cls_out" }).apply(x);
    var logits = TF.layers.dense({ units: m.numClasses, useBias: true, name: "head" }).apply(cls);
    return TF.model({ inputs: input, outputs: logits });
  }

  function build(classCount, opts) {
    opts = opts || {};
    var size = opts.inputSize || 160;
    return buildViT({
      imgSize: size,
      patchSize: opts.patchSize || 16,
      inChans: 3,
      numClasses: classCount,
      embedDim: opts.embedDim || 96,
      depth: opts.depth || 6,
      numHeads: opts.numHeads || 4,
      mlpRatio: opts.mlpRatio || 4.0,
      dropout: opts.dropout == null ? 0.1 : opts.dropout,
      mean: opts.mean == null ? 0.5 : opts.mean,
      std: opts.std == null ? 0.5 : opts.std,
      seed: opts.seed || 11
    });
  }

  function mulberry32(seed) {
    var t = seed >>> 0;
    return function () {
      t += 0x6d2b79f5;
      var r = t;
      r = Math.imul(r ^ (r >>> 15), r | 1);
      r ^= r + Math.imul(r ^ (r >>> 7), r | 61);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  }

  // 从样本 .data(Uint8 RGB) 组装 batch，值 0..1；可选旋转/平移增强（最近邻）
  function makeBatch(items, size, augment, rng) {
    var B = items.length, n = size * size * 3;
    var out = new Float32Array(B * n);
    for (var bi = 0; bi < B; bi++) {
      var src = items[bi].data, base = bi * n;
      var rot = augment && rng ? (rng() * 2 - 1) * augment.rotation : 0;
      var tx = augment && rng ? (rng() * 2 - 1) * augment.translate * size : 0;
      var ty = augment && rng ? (rng() * 2 - 1) * augment.translate * size : 0;
      if (!augment || (rot === 0 && tx === 0 && ty === 0)) {
        for (var p = 0; p < n; p++) out[base + p] = src[p] / 255;
        continue;
      }
      var rad = rot * Math.PI / 180, cos = Math.cos(-rad), sin = Math.sin(-rad), c = (size - 1) / 2;
      for (var y = 0; y < size; y++) {
        for (var x = 0; x < size; x++) {
          var sx = cos * (x - c) - sin * (y - c) + c + tx;
          var sy = sin * (x - c) + cos * (y - c) + c + ty;
          var sx0 = Math.round(sx), sy0 = Math.round(sy);
          var o = base + (y * size + x) * 3;
          if (sx0 >= 0 && sx0 < size && sy0 >= 0 && sy0 < size) {
            var si = (sy0 * size + sx0) * 3;
            out[o] = src[si] / 255; out[o + 1] = src[si + 1] / 255; out[o + 2] = src[si + 2] / 255;
          }
        }
      }
    }
    return out;
  }

  function makeLabels(items) {
    var out = new Int32Array(items.length);
    for (var i = 0; i < items.length; i++) out[i] = items[i].labelIndex;
    return out;
  }

  function smoothingCE(logits, labels, classCount, smooth) {
    var onehot = TF.oneHot(labels, classCount).cast("float32");
    var target = smooth > 0
      ? onehot.mul(1 - smooth).add(TF.sub(1, onehot).mul(smooth / (classCount - 1)))
      : onehot;
    return TF.logSoftmax(logits).mul(target).sum(1).neg().mean();
  }

  async function evaluate(model, samples, size, classCount) {
    if (!samples.length) return { accuracy: 0, f1: 0, matrix: [], count: 0 };
    var preds = [], truths = [], batch = 32;
    for (var i = 0; i < samples.length; i += batch) {
      var chunk = samples.slice(i, i + batch);
      var xs = TF.tensor4d(makeBatch(chunk, size, null, null), [chunk.length, size, size, 3]);
      var out = model.predict(xs);
      var idx = out.argMax(1);
      var arr = idx.dataSync();
      for (var k = 0; k < arr.length; k++) { preds.push(arr[k]); truths.push(chunk[k].labelIndex); }
      idx.dispose(); out.dispose(); xs.dispose();
      await TF.nextFrame();
    }
    var m = Metrics.confusion(preds, truths, classCount);
    return { accuracy: Metrics.accuracy(m), f1: Metrics.macroF1(m), matrix: m, count: samples.length };
  }

  async function train(model, trainSamples, valSamples, opts, cb) {
    opts = opts || {}; cb = cb || {};
    var size = opts.inputSize, classCount = opts.classCount;
    var epochs = Math.max(1, opts.epochs | 0), batch = Math.max(1, opts.batch | 0);
    var startEpoch = opts.startEpoch || 0;
    var history = opts.history || [];
    var working = trainSamples.slice();
    var seed = opts.seed || 42;
    var baseLr = opts.lr || 0.001;
    var wd = opts.weightDecay || 0, clip = opts.gradClip || 0, smooth = opts.labelSmoothing || 0;
    var augment = opts.augment;
    var optimizer = tf.train.adam(baseLr);
    var stepsPerEpoch = Math.ceil(working.length / batch);
    var totalSteps = Math.max(1, (startEpoch + epochs) * stepsPerEpoch);
    // 续训时接着断点轮次继续余弦学习率曲线，避免重新从峰值学习率开始
    var step = startEpoch * stepsPerEpoch;
    var stepsInRun = 0;
    // 优化器动量未恢复时先做两轮学习率热身，避免冷动量击穿已收敛的权重
    var warmupSteps = opts.coldOptimizer ? Math.max(1, 2 * stepsPerEpoch) : 0;
    var bestWeights = null, bestAcc = -1;

    function dropBest() {
      if (!bestWeights) return;
      bestWeights.forEach(function (t) { try { t.dispose(); } catch (e) { /* ignore */ } });
      bestWeights = null;
    }
    function keepBest() {
      dropBest();
      bestWeights = model.getWeights().map(function (t) { return TF.keep(t.clone()); });
    }

    for (var ep = startEpoch; ep < startEpoch + epochs; ep++) {
      var rng = mulberry32(seed + ep);
      var order = working.slice();
      for (var i = order.length - 1; i > 0; i--) {
        var j = Math.floor(rng() * (i + 1)), tmp = order[i]; order[i] = order[j]; order[j] = tmp;
      }
      var lossSum = 0, seen = 0, batches = 0;
      for (var bi = 0; bi < order.length; bi += batch) {
        if (opts.isStop && opts.isStop()) {
          dropBest();
          cb.onLog && cb.onLog("已暂停：完成 " + (ep - startEpoch) + " 个 epoch");
          return { paused: true, epochsDone: ep - startEpoch, history: history };
        }
        await (opts.onYield ? opts.onYield() : TF.nextFrame());
        var chunk = order.slice(bi, bi + batch);
        var xs = TF.tensor4d(makeBatch(chunk, size, augment, rng), [chunk.length, size, size, 3]);
        var yt = TF.tensor1d(makeLabels(chunk), "int32");
        var progress = Math.min(1, step / totalSteps);
        var lr = baseLr * (1 + Math.cos(Math.PI * progress)) / 2;
        if (warmupSteps && stepsInRun < warmupSteps) lr *= 0.15 + 0.85 * (stepsInRun / warmupSteps);
        optimizer.learningRate = lr;

        var lg = TF.variableGrads(function () {
          return TF.tidy(function () {
            var logits = model.apply(xs, { training: true });
            return smoothingCE(logits, yt, classCount, smooth);
          });
        });
        var grads = lg.grads;
        var gradNorm = 0;
        if (clip > 0) {
          var sq = 0;
          for (var gn in grads) {
            var gsq = TF.tidy(function () { return TF.sum(TF.square(grads[gn])); });
            sq += gsq.dataSync()[0];
            gsq.dispose();
          }
          gradNorm = Math.sqrt(sq);
          if (gradNorm > clip) {
            var scale = clip / (gradNorm + 1e-6);
            for (var gk in grads) { var g2 = grads[gk].mul(scale); grads[gk].dispose(); grads[gk] = g2; }
          }
        }
        // 先取损失再更新，数值异常时不再写入权重
        var lv = lg.value.dataSync()[0];
        var finite = isFinite(lv) && isFinite(gradNorm);
        if (finite) optimizer.applyGradients(grads);
        if (finite && wd > 0) {
          for (var wi = 0; wi < model.trainableWeights.length; wi++) {
            var w = model.trainableWeights[wi];
            var v = w.read(), scaled = v.mul(lr * wd), shrunk = v.sub(scaled);
            w.write(shrunk); scaled.dispose(); shrunk.dispose();
          }
        }

        lossSum += finite ? lv * chunk.length : 0; seen += chunk.length; batches++;
        lg.value.dispose();
        for (var dk in grads) grads[dk].dispose();
        xs.dispose(); yt.dispose();
        step++; stepsInRun++;
        if (!finite) {
          if (bestWeights) model.setWeights(bestWeights);
          dropBest();
          cb.onLog && cb.onLog("训练数值异常（loss=" + lv + "），已回滚到最佳权重并停止");
          return { paused: true, collapsed: true, history: history };
        }
        if (cb.onBatch) cb.onBatch(ep + 1, Math.min(bi + chunk.length, order.length), order.length, lossSum / seen);
      }

      var val = await evaluate(model, valSamples, size, classCount);
      // 指标塌陷：回滚到最佳权重并停止，避免继续训练把好模型覆盖掉
      if (bestWeights && bestAcc >= 0.5 && val.accuracy < bestAcc - 0.4) {
        model.setWeights(bestWeights);
        dropBest();
        cb.onLog && cb.onLog("检测到训练塌陷：验证准确率 " + val.accuracy.toFixed(2) + " 远低于最佳 " + bestAcc.toFixed(2) + "，已回滚到最佳权重并停止");
        cb.onFinish && cb.onFinish(history);
        return { paused: true, collapsed: true, history: history };
      }
      var rec = { epoch: ep + 1, loss: batches ? lossSum / seen : 0, valAccuracy: val.accuracy, valF1: val.f1 };
      history.push(rec);
      if (val.accuracy > bestAcc) { bestAcc = val.accuracy; keepBest(); }
      if (cb.onPreview) await cb.onPreview(rec, val);
      cb.onEpoch && cb.onEpoch(rec, val);
      await TF.nextFrame();
    }
    dropBest();
    cb.onFinish && cb.onFinish(history);
    return { paused: false, epochsDone: history.length - startEpoch, history: history };
  }

  async function predict(model, bitmap, size, classes) {
    var data = DataLoader.toUint8(bitmap, size);
    var xs = TF.tensor4d(makeBatch([{ data: data }], size, null, null), [1, size, size, 3]);
    var probs = TF.tidy(function () {
      return Array.from(TF.softmax(model.predict(xs).reshape([-1])).dataSync());
    });
    xs.dispose();
    var out = [];
    for (var i = 0; i < probs.length; i++) out.push({ name: classes[i] || ("C" + i), prob: probs[i] });
    out.sort(function (a, b) { return b.prob - a.prob; });
    return out;
  }

  function abToBase64(buffer) {
    var bytes = new Uint8Array(buffer), binary = "", chunk = 0x8000;
    for (var i = 0; i < bytes.length; i += chunk) binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    return btoa(binary);
  }
  function strToBase64(text) { return btoa(unescape(encodeURIComponent(text))); }

  async function save(model) {
    var saved = null;
    await model.save(tf.io.withSaveHandler(function (artifacts) {
      saved = artifacts;
      return Promise.resolve({ modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON" } });
    }));
    if (!saved) throw new Error("模型保存失败");
    var modelJson = {
      format: "layers-model",
      generatedBy: "tfjs " + (tf.version ? tf.version.tfjs : ""),
      convertedBy: null,
      modelTopology: saved.modelTopology,
      weightsManifest: [{ paths: ["weights.bin"], weights: saved.weightSpecs }]
    };
    return [
      { name: "model.json", base64: strToBase64(JSON.stringify(modelJson)) },
      { name: "weights.bin", base64: abToBase64(saved.weightData) }
    ];
  }

  window.VitModel = {
    build: build,
    buildViT: buildViT,
    train: train,
    evaluate: evaluate,
    predict: predict,
    save: save,
    countParameters: function (model) { return model.countParams(); }
  };
})();
