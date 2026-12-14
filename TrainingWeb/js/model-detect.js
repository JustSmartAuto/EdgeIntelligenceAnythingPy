/* 定位模型：轻量 CNN + 7×7 网格回归（单阶段检测，自定义多任务 loss） */
(function () {
  "use strict";

  function sigmoid(v) { return 1 / (1 + Math.exp(-v)); }

  /** 自定义 loss：obj BCE（正样本加权）+ 正样本框 Huber + 正样本类别 CE */
  function makeLoss(classCount) {
    return function (yTrue, yPred) {
      return tf.tidy(function () {
        var objT = yTrue.slice([0, 0, 0, 0], [-1, -1, -1, 1]);
        var boxT = yTrue.slice([0, 0, 0, 1], [-1, -1, -1, 4]);
        var clsT = yTrue.slice([0, 0, 0, 5], [-1, -1, -1, classCount]);
        var objL = yPred.slice([0, 0, 0, 0], [-1, -1, -1, 1]);
        var boxL = yPred.slice([0, 0, 0, 1], [-1, -1, -1, 4]);
        var clsL = yPred.slice([0, 0, 0, 5], [-1, -1, -1, classCount]);

        // 正样本权重 5，负样本 1，抑制大面积背景主导
        var weights = tf.scalar(1).add(objT.mul(4));
        var objLoss = tf.losses.sigmoidCrossEntropy(objT, objL, weights);

        var boxP = tf.sigmoid(boxL);
        var posCount = objT.sum().add(tf.scalar(1e-6));
        var boxLoss = tf.losses.huberLoss(boxT, boxP, objT).mul(5);

        var logitMax = clsL.max(-1, true);
        var logSoft = clsL.sub(logitMax).sub(clsL.sub(logitMax).exp().sum(-1, true).log());
        var ce = logSoft.mul(clsT).sum(-1).neg(); // [b, grid, grid]
        var clsLoss = ce.mul(objT.squeeze([-1])).sum().div(posCount);

        return objLoss.add(boxLoss).add(clsLoss);
      });
    };
  }

  function build(classCount, opts) {
    opts = opts || {};
    var size = opts.inputSize || 224;
    var grid = opts.grid || 7;
    var lr = opts.lr || 0.001;

    var backbone = tf.sequential();
    var strides = Math.max(0, Math.round(Math.log(size / grid) / Math.log(2))); // 224/7 → 5 级
    var filters = [16, 32, 64, 128, 256];
    for (var i = 0; i < strides; i++) {
      backbone.add(tf.layers.conv2d({
        inputShape: i === 0 ? [size, size, 3] : undefined,
        filters: filters[Math.min(i, filters.length - 1)],
        kernelSize: 3, strides: 2, padding: "same",
        activation: "relu", kernelInitializer: "heNormal"
      }));
      if (i === 1) backbone.add(tf.layers.batchNormalization());
    }
    backbone.add(tf.layers.conv2d({
      filters: 256, kernelSize: 3, padding: "same",
      activation: "relu", kernelInitializer: "heNormal"
    }));

    var head = tf.layers.conv2d({
      filters: 5 + classCount, kernelSize: 1, activation: "linear",
      kernelInitializer: "heNormal"
    }).apply(backbone.outputs[0]);

    var model = tf.model({ inputs: backbone.inputs, outputs: head });
    model.compile({
      optimizer: tf.train.adam(lr),
      loss: makeLoss(classCount)
    });
    return model;
  }

  function nms(boxes, iouThresh) {
    var sorted = boxes.slice().sort(function (a, b) { return b.score - a.score; });
    var keep = [];
    sorted.forEach(function (b) {
      for (var i = 0; i < keep.length; i++) {
        if (keep[i].classId === b.classId &&
            Metrics.iouBox(keep[i], b) >= iouThresh)
          return;
      }
      keep.push(b);
    });
    return keep;
  }

  /** raw [grid,grid,5+C] → 归一化框 + 类别 + 置信度（含 NMS） */
  function decodeGrid(raw, opts) {
    var grid = opts.grid, classCount = opts.classCount;
    var ch = 5 + classCount;
    var out = [];
    for (var gy = 0; gy < grid; gy++) {
      for (var gx = 0; gx < grid; gx++) {
        var base = (gy * grid + gx) * ch;
        var score = sigmoid(raw[base]);
        if (score < opts.threshold) continue;
        var tx = sigmoid(raw[base + 1]);
        var ty = sigmoid(raw[base + 2]);
        var tw = sigmoid(raw[base + 3]);
        var th = sigmoid(raw[base + 4]);
        var best = 0, bestV = raw[base + 5];
        for (var c = 1; c < classCount; c++) {
          if (raw[base + 5 + c] > bestV) { bestV = raw[base + 5 + c]; best = c; }
        }
        var cx = (gx + tx) / grid, cy = (gy + ty) / grid;
        out.push({
          x: cx - tw / 2, y: cy - th / 2, w: tw, h: th,
          classId: best, score: score
        });
      }
    }
    return nms(out, 0.45);
  }

  async function evaluate(model, samples, opts) {
    var batch = 8;
    var preds = [], truths = [];
    for (var i = 0; i < samples.length; i += batch) {
      var chunk = samples.slice(i, i + batch);
      var xs = DataLoader.makeBatchTensor(chunk, opts.inputSize);
      var out = model.predict(xs);
      var arr = out.arraySync();
      out.dispose();
      xs.dispose();
      for (var k = 0; k < chunk.length; k++) {
        preds.push(decodeGrid(arr[k], {
          grid: opts.grid, classCount: opts.classCount, threshold: opts.threshold || 0.4
        }).map(function (d) {
          return { classId: d.classId, score: d.score, box: { x: d.x, y: d.y, w: d.w, h: d.h } };
        }));
        truths.push((chunk[k].boxes || []).map(function (b) {
          return { classId: b.classId, box: { x: b.x - b.w / 2, y: b.y - b.h / 2, w: b.w, h: b.h } };
        }));
      }
      await tf.nextFrame();
    }
    var mAP = Metrics.mapAtIoU(preds, truths, opts.classCount, 0.5);
    var boxCount = 0;
    truths.forEach(function (t) { boxCount += t.length; });
    return { mAP50: mAP, count: samples.length, boxCount: boxCount };
  }

  /**
   * opts: { epochs, batch, inputSize, grid, classCount, patience, startEpoch, isStop, history }
   * cb: { onBatch, onEpoch, onLog, onFinish }
   */
  async function train(model, trainSamples, valSamples, opts, cb) {
    cb = cb || {};
    var size = opts.inputSize, grid = opts.grid, classCount = opts.classCount;
    var epochs = Math.max(1, opts.epochs | 0);
    var batch = Math.max(1, opts.batch | 0);
    var start = opts.startEpoch || 0;
    var history = opts.history || [];
    var best = -1, badEpochs = 0;
    if (history.length) {
      for (var ri = 0; ri < history.length; ri++) {
        var rv = history[ri].valMAP50;
        if (typeof rv === "number" && !isNaN(rv)) {
          if (rv > best + 1e-4) { best = rv; badEpochs = 0; } else badEpochs++;
        }
      }
    }

    for (var ep = start; ep < start + epochs; ep++) {
      var order = DataLoader.shuffle(trainSamples.slice(), 4409 + ep * 97);
      var lossSum = 0, batches = 0;
      for (var i = 0; i < order.length; i += batch) {
        if (opts.isStop && opts.isStop()) {
          cb.onLog && cb.onLog("已暂停：完成 " + (ep - start) + " 个 epoch");
          return { paused: true, history: history };
        }
        await (opts.onYield ? opts.onYield() : tf.nextFrame());
        var chunk = order.slice(i, i + batch);
        var xs = DataLoader.makeBatchTensor(chunk, size);
        var ys = DataLoader.makeDetectLabelTensor(chunk, grid, classCount);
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

      var val = await evaluate(model, valSamples, {
        inputSize: size, grid: grid, classCount: classCount, threshold: 0.4
      });
      var rec = { epoch: ep + 1, loss: batches ? lossSum / batches : 0, valMAP50: val.mAP50 };
      history.push(rec);
      if (cb.onPreview) await cb.onPreview(rec, val);
      cb.onEpoch && cb.onEpoch(rec, val);

      if (val.mAP50 > best + 1e-4) {
        best = val.mAP50; badEpochs = 0;
      } else {
        badEpochs++;
        if (opts.patience > 0 && badEpochs >= opts.patience) {
          cb.onLog && cb.onLog("早停：mAP@0.5 " + opts.patience + " 轮未提升");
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

  async function predict(model, bitmap, opts) {
    var data = DataLoader.toUint8(bitmap, opts.inputSize);
    var xs = DataLoader.makeBatchTensor([{ data: data }], opts.inputSize);
    var out = model.predict(xs);
    var raw = out.arraySync()[0];
    out.dispose();
    xs.dispose();
    var dets = decodeGrid(raw, {
      grid: opts.grid, classCount: opts.classCount, threshold: opts.threshold || 0.4
    });
    return dets.map(function (d) {
      return {
        classId: d.classId,
        className: (opts.classes || [])[d.classId] || ("C" + d.classId),
        score: d.score,
        box: {
          x: d.x * bitmap.width, y: d.y * bitmap.height,
          w: d.w * bitmap.width, h: d.h * bitmap.height
        }
      };
    });
  }

  window.DetectModel = {
    build: build,
    train: train,
    evaluate: evaluate,
    decodeGrid: decodeGrid,
    save: save,
    predict: predict,
    strToBase64: strToBase64
  };
})();
