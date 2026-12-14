/* 分割模型：U-Net-lite（编码-解码 + 跳连），单通道前景/背景，BCE + Dice loss */
(function () {
  "use strict";

  function convBlock(input, filters) {
    var x = tf.layers.conv2d({
      filters: filters, kernelSize: 3, padding: "same",
      activation: "relu", kernelInitializer: "heNormal"
    }).apply(input);
    x = tf.layers.batchNormalization().apply(x);
    x = tf.layers.conv2d({
      filters: filters, kernelSize: 3, padding: "same",
      activation: "relu", kernelInitializer: "heNormal"
    }).apply(x);
    return x;
  }

  function upBlock(input, skip, filters) {
    var x = tf.layers.upSampling2d({ size: [2, 2] }).apply(input);
    x = tf.layers.concatenate().apply([x, skip]);
    x = tf.layers.conv2d({
      filters: filters, kernelSize: 3, padding: "same",
      activation: "relu", kernelInitializer: "heNormal"
    }).apply(x);
    return x;
  }

  function makeLoss() {
    return function (yTrue, yPred) {
      return tf.tidy(function () {
        var bce = tf.losses.sigmoidCrossEntropy(yTrue, yPred);
        var p = tf.sigmoid(yPred);
        var inter = yTrue.mul(p).sum();
        var denom = yTrue.sum().add(p.sum()).add(tf.scalar(1e-6));
        var dice = tf.scalar(1).sub(inter.mul(2).div(denom));
        return bce.add(dice);
      });
    };
  }

  function build(opts) {
    opts = opts || {};
    var size = opts.inputSize || 256;
    var lr = opts.lr || 0.001;
    var input = tf.input({ shape: [size, size, 3] });

    var c1 = convBlock(input, 16);                                       // size
    var p1 = tf.layers.maxPooling2d({ poolSize: 2 }).apply(c1);          // /2
    var c2 = convBlock(p1, 32);
    var p2 = tf.layers.maxPooling2d({ poolSize: 2 }).apply(c2);          // /4
    var c3 = convBlock(p2, 64);
    var p3 = tf.layers.maxPooling2d({ poolSize: 2 }).apply(c3);          // /8
    var c4 = convBlock(p3, 128);
    var p4 = tf.layers.maxPooling2d({ poolSize: 2 }).apply(c4);          // /16
    var b = convBlock(p4, 256);

    var u4 = upBlock(b, c4, 128);
    var u3 = upBlock(u4, c3, 64);
    var u2 = upBlock(u3, c2, 32);
    var u1 = upBlock(u2, c1, 16);
    var out = tf.layers.conv2d({
      filters: 1, kernelSize: 1, activation: "linear"
    }).apply(u1);

    var model = tf.model({ inputs: input, outputs: out });
    model.compile({
      optimizer: tf.train.adam(lr),
      loss: makeLoss()
    });
    return model;
  }

  async function evaluate(model, samples, opts) {
    var size = opts.inputSize;
    var batch = 4;
    var tp = 0, fp = 0, fn = 0;
    for (var i = 0; i < samples.length; i += batch) {
      var chunk = samples.slice(i, i + batch);
      var xs = DataLoader.makeSegmentBatchTensor(chunk, size);
      var out = model.predict(xs);
      var probabilities = tf.sigmoid(out);
      var pred = probabilities.dataSync();
      probabilities.dispose();
      out.dispose();
      xs.dispose();
      for (var k = 0; k < chunk.length; k++) {
        var truth = chunk[k].mask;
        var base = k * size * size;
        for (var p = 0; p < truth.length; p++) {
          var pv = pred[base + p] >= 0.5 ? 1 : 0;
          var tv = truth[p] ? 1 : 0;
          if (pv && tv) tp++;
          else if (pv) fp++;
          else if (tv) fn++;
        }
      }
      await tf.nextFrame();
    }
    var dice = (2 * tp + fp + fn) ? (2 * tp) / (2 * tp + fp + fn) : 0;
    var iou = (tp + fp + fn) ? tp / (tp + fp + fn) : 0;
    var pos = 0;
    samples.forEach(function (s) { if (s.fgRatio > 0) pos++; });
    return { dice: dice, iou: iou, count: samples.length, positives: pos };
  }

  /**
   * opts: { epochs, batch, inputSize, patience, startEpoch, isStop, history }
   * cb: { onBatch, onEpoch, onLog, onFinish }
   */
  async function train(model, trainSamples, valSamples, opts, cb) {
    cb = cb || {};
    var size = opts.inputSize;
    var epochs = Math.max(1, opts.epochs | 0);
    var batch = Math.max(1, opts.batch | 0);
    var start = opts.startEpoch || 0;
    var history = opts.history || [];
    var best = -1, badEpochs = 0;
    if (history.length) {
      for (var ri = 0; ri < history.length; ri++) {
        var rv = history[ri].valDice;
        if (typeof rv === "number" && !isNaN(rv)) {
          if (rv > best + 1e-4) { best = rv; badEpochs = 0; } else badEpochs++;
        }
      }
    }

    for (var ep = start; ep < start + epochs; ep++) {
      var order = DataLoader.shuffle(trainSamples.slice(), 6151 + ep * 89);
      var lossSum = 0, batches = 0;
      for (var i = 0; i < order.length; i += batch) {
        if (opts.isStop && opts.isStop()) {
          cb.onLog && cb.onLog("已暂停：完成 " + (ep - start) + " 个 epoch");
          return { paused: true, history: history };
        }
        await (opts.onYield ? opts.onYield() : tf.nextFrame());
        var chunk = order.slice(i, i + batch);
        var xs = DataLoader.makeSegmentBatchTensor(chunk, size);
        var ys = DataLoader.makeSegmentMaskTensor(chunk, size);
        var loss;
        try {
          loss = await model.trainOnBatch(xs, ys);
        } finally {
          xs.dispose();
          ys.dispose();
        }
        lossSum += Array.isArray(loss) ? loss[0] : loss;
        batches++;
        cb.onBatch && cb.onBatch(ep + 1, i + chunk.length, order.length, lossSum / batches);
      }

      var val = await evaluate(model, valSamples, { inputSize: size });
      var rec = { epoch: ep + 1, loss: batches ? lossSum / batches : 0, valDice: val.dice, valIoU: val.iou };
      history.push(rec);
      if (cb.onPreview) await cb.onPreview(rec, val);
      cb.onEpoch && cb.onEpoch(rec, val);

      if (val.dice > best + 1e-4) {
        best = val.dice; badEpochs = 0;
      } else {
        badEpochs++;
        if (opts.patience > 0 && badEpochs >= opts.patience) {
          cb.onLog && cb.onLog("早停：Dice " + opts.patience + " 轮未提升");
          break;
        }
      }
      await tf.nextFrame();
    }
    cb.onFinish && cb.onFinish(history);
    return { paused: false, history: history };
  }

  function abToBase64(buffer) {
    var bytes = new Uint8Array(buffer);
    var binary = "";
    var chunk = 0x8000;
    for (var i = 0; i < bytes.length; i += chunk)
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    return btoa(binary);
  }
  function strToBase64(text) {
    return btoa(unescape(encodeURIComponent(text)));
  }

  async function save(model) {
    var saved = null;
    await model.save(tf.io.withSaveHandler(function (artifacts) {
      saved = artifacts;
      return Promise.resolve({
        modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON" }
      });
    }));
    if (!saved) throw new Error("模型保存失败");
    var modelJson = {
      format: "layers-model",
      generatedBy: "tfjs 4.22.0",
      convertedBy: null,
      modelTopology: saved.modelTopology,
      weightsManifest: [{ paths: ["weights.bin"], weights: saved.weightSpecs }]
    };
    return [
      { name: "model.json", base64: strToBase64(JSON.stringify(modelJson)) },
      { name: "weights.bin", base64: abToBase64(saved.weightData) }
    ];
  }

  /** 单图推理，返回 size×size 的二值掩膜（Uint8Array） */
  async function predict(model, bitmap, opts) {
    var size = opts.inputSize;
    var data = DataLoader.toUint8(bitmap, size);
    var t = tf.tensor4d(data, [1, size, size, 3], "int32").toFloat().div(255);
    var xs = t;
    var out = model.predict(xs);
    var probabilities = tf.sigmoid(out);
    var arr = probabilities.dataSync();
    probabilities.dispose();
    out.dispose();
    xs.dispose();
    var mask = new Uint8Array(size * size);
    var fg = 0;
    for (var i = 0; i < mask.length; i++) {
      var v = arr[i] >= 0.5 ? 1 : 0;
      mask[i] = v;
      fg += v;
    }
    return { size: size, mask: mask, fgRatio: fg / mask.length };
  }

  window.SegmentModel = {
    build: build,
    train: train,
    evaluate: evaluate,
    save: save,
    predict: predict,
    strToBase64: strToBase64
  };
})();
