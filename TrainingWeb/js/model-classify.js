/* 分类模型：轻量 CNN（从零训练，离线无预训练权重） + 训练循环 + 保存/推理 */
(function () {
  "use strict";

  function build(classCount, opts) {
    opts = opts || {};
    var size = opts.inputSize || 160;
    var model = tf.sequential();
    model.add(tf.layers.conv2d({
      inputShape: [size, size, 3], filters: 16, kernelSize: 3, strides: 2,
      padding: "same", activation: "relu", kernelInitializer: "heNormal"
    }));
    model.add(tf.layers.batchNormalization());
    model.add(tf.layers.conv2d({ filters: 32, kernelSize: 3, strides: 2, padding: "same", activation: "relu", kernelInitializer: "heNormal" }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    model.add(tf.layers.conv2d({ filters: 64, kernelSize: 3, strides: 2, padding: "same", activation: "relu", kernelInitializer: "heNormal" }));
    model.add(tf.layers.batchNormalization());
    model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    model.add(tf.layers.conv2d({ filters: 96, kernelSize: 3, strides: 2, padding: "same", activation: "relu", kernelInitializer: "heNormal" }));
    model.add(tf.layers.globalAveragePooling2d({}));
    model.add(tf.layers.dropout({ rate: 0.3 }));
    model.add(tf.layers.dense({ units: classCount, activation: "softmax", kernelInitializer: "heNormal" }));
    model.compile({
      optimizer: tf.train.adam(opts.lr || 0.001),
      loss: "categoricalCrossentropy",
      metrics: ["accuracy"]
    });
    return model;
  }

  /** 少数类过采样，近似类别权重（trainOnBatch 不支持 sampleWeight） */
  function oversample(samples, counts, maxFactor) {
    if (!counts || !counts.length)
      return samples.slice();
    var maxCount = Math.max.apply(null, counts);
    var out = [];
    samples.forEach(function (s) {
      out.push(s);
      var c = counts[s.labelIndex] || 1;
      if (c > 0 && c < maxCount) {
        var extra = Math.min(Math.round(maxCount / c) - 1, (maxFactor || 2) - 1);
        for (var i = 0; i < extra; i++)
          out.push(s);
      }
    });
    return out;
  }

  async function evaluate(model, samples, size, classCount) {
    if (!samples.length)
      return { accuracy: 0, f1: 0, matrix: [], count: 0 };
    var preds = [], truths = [];
    var batch = 32;
    for (var i = 0; i < samples.length; i += batch) {
      var chunk = samples.slice(i, i + batch);
      var xs = DataLoader.makeBatchTensor(chunk, size);
      var out = model.predict(xs);
      var idx = out.argMax(1);
      var arr = idx.dataSync();
      for (var k = 0; k < arr.length; k++) {
        preds.push(arr[k]);
        truths.push(chunk[k].labelIndex);
      }
      idx.dispose();
      out.dispose();
      xs.dispose();
      await tf.nextFrame();
    }
    var matrix = Metrics.confusion(preds, truths, classCount);
    return {
      accuracy: Metrics.accuracy(matrix),
      f1: Metrics.macroF1(matrix),
      matrix: matrix,
      perClass: Metrics.perClass(matrix, new Array(classCount).fill("")),
      count: samples.length
    };
  }

  /**
   * 训练主循环。
   * opts: { epochs, batch, inputSize, classCount, classWeights, patience, startEpoch, isStop }
   * cb: { onLog, onBatch, onEpoch, onFinish }
   */
  async function train(model, trainSamples, valSamples, opts, cb) {
    cb = cb || {};
    var size = opts.inputSize;
    var classCount = opts.classCount;
    var epochs = Math.max(1, opts.epochs | 0);
    var batch = Math.max(1, opts.batch | 0);
    var startEpoch = opts.startEpoch || 0;
    var working = opts.classWeights ? oversample(trainSamples, opts.counts, 2) : trainSamples.slice();
    var history = opts.history || [];
    var bestAcc = -1, badEpochs = 0;
    if (history.length) {
      for (var ri = 0; ri < history.length; ri++) {
        var rv = history[ri].valAccuracy;
        if (typeof rv === "number" && !isNaN(rv)) {
          if (rv > bestAcc + 0.0001) { bestAcc = rv; badEpochs = 0; } else badEpochs++;
        }
      }
    }

    for (var ep = startEpoch; ep < startEpoch + epochs; ep++) {
      var order = DataLoader.shuffle(working.slice(), 7919 + ep * 131);
      var lossSum = 0, batches = 0;
      for (var i = 0; i < order.length; i += batch) {
        if (opts.isStop && opts.isStop()) {
          cb.onLog && cb.onLog("已暂停：完成 " + (ep - startEpoch) + " 个 epoch");
          return { paused: true, epochsDone: ep - startEpoch, history: history };
        }
        await (opts.onYield ? opts.onYield() : tf.nextFrame());
        var chunk = order.slice(i, i + batch);
        var xs = DataLoader.makeBatchTensor(chunk, size);
        var ys = DataLoader.makeLabelTensor(chunk, classCount);
        var loss;
        try {
          loss = await model.trainOnBatch(xs, ys);
        } finally {
          xs.dispose();
          ys.dispose();
        }
        var lv = Array.isArray(loss) ? loss[0] : loss;
        if (!isFinite(lv)) {
          cb.onLog && cb.onLog("训练数值异常（loss=" + lv + "），已停止训练");
          return { paused: true, history: history };
        }
        lossSum += lv;
        batches++;
        if (cb.onBatch)
          cb.onBatch(ep + 1, i + chunk.length, order.length, lossSum / batches);
      }

      var val = await evaluate(model, valSamples, size, classCount);
      var rec = {
        epoch: ep + 1,
        loss: batches ? lossSum / batches : 0,
        valAccuracy: val.accuracy,
        valF1: val.f1
      };
      history.push(rec);
      if (cb.onPreview) await cb.onPreview(rec, val);
      cb.onEpoch && cb.onEpoch(rec, val);

      if (val.accuracy > bestAcc + 0.0001) {
        bestAcc = val.accuracy;
        badEpochs = 0;
      } else {
        badEpochs++;
        if (opts.patience > 0 && badEpochs >= opts.patience) {
          cb.onLog && cb.onLog("早停：验证准确率 " + opts.patience + " 轮未提升");
          break;
        }
      }
      await tf.nextFrame();
    }
    cb.onFinish && cb.onFinish(history);
    return { paused: false, epochsDone: history.length - startEpoch, history: history };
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

  /** 保存为 tfjs LayersModel 文件（model.json + weights.bin），返回 [{name, base64}] */
  async function save(model) {
    var saved = null;
    await model.save(tf.io.withSaveHandler(function (artifacts) {
      saved = artifacts;
      return Promise.resolve({
        modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON" }
      });
    }));
    if (!saved)
      throw new Error("模型保存失败");
    var modelJson = {
      format: "layers-model",
      generatedBy: "tfjs 4.22.0",
      convertedBy: null,
      modelTopology: saved.modelTopology,
      weightsManifest: [{
        paths: ["weights.bin"],
        weights: saved.weightSpecs
      }]
    };
    return [
      { name: "model.json", base64: strToBase64(JSON.stringify(modelJson)) },
      { name: "weights.bin", base64: abToBase64(saved.weightData) }
    ];
  }

  async function predict(model, bitmap, size, classes) {
    var data = DataLoader.toUint8(bitmap, size);
    var xs = DataLoader.makeBatchTensor([{ data: data }], size);
    var out = model.predict(xs);
    var probs = Array.from(out.dataSync());
    out.dispose();
    xs.dispose();
    return probs.map(function (p, i) {
      return { name: classes[i] || ("C" + i), prob: p };
    }).sort(function (a, b) { return b.prob - a.prob; });
  }

  window.ClassifyModel = {
    build: build,
    train: train,
    evaluate: evaluate,
    save: save,
    predict: predict,
    strToBase64: strToBase64
  };
})();
