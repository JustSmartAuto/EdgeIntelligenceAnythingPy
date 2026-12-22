// 微调循环：只更新 LoRA 变量，Adam + warmup·cosine + L2 + 梯度裁剪。
'use strict';
const tf = (typeof window !== 'undefined' && window.tf) || require('@tensorflow/tfjs');
const { shuffleIndices } = require('./common');
const { auxLoss } = require('./wrap');

function lrAt(step, total, baseLr, minLr, warmupRatio) {
  const warmup = Math.max(0, Math.min(0.9, warmupRatio || 0));
  const t = total > 0 ? step / total : 1;
  if (warmup > 0 && t < warmup) return baseLr * (t / warmup);
  const progress = warmup >= 1 ? 1 : (t - warmup) / (1 - warmup);
  return minLr + 0.5 * (baseLr - minLr) * (1 + Math.cos(Math.PI * Math.max(0, Math.min(1, progress))));
}

function sliceBatch(tensors, start, size) {
  const xs = tensors.xs;
  const ys = tensors.ys;
  const n = Math.min(size, xs.shape[0] - start);
  return {
    xb: tensors.xs.slice([start, 0, 0, 0], [n].concat(xs.shape.slice(1))),
    yb: tensors.ys.slice([start], [n]),
    count: n,
  };
}

async function evaluate(model, tensors, batchSize, classes) {
  const total = tensors.xs.shape[0];
  let lossSum = 0;
  let correct = 0;
  for (let start = 0; start < total; start += batchSize) {
    const { xb, yb, count } = sliceBatch(tensors, start, batchSize);
    const { loss, acc } = tf.tidy(() => {
      const probs = model.apply(xb, { training: false });
      const oh = tf.oneHot(yb, classes);
      const ce = tf.neg(tf.mean(tf.sum(tf.mul(oh, tf.log(tf.add(probs, 1e-7))), -1)));
      const accuracy = tf.mean(tf.cast(
        tf.equal(tf.argMax(probs, -1), tf.cast(yb, 'int32')), 'float32'));
      return { loss: ce.dataSync()[0], acc: accuracy.dataSync()[0] };
    });
    lossSum += loss * count;
    correct += acc * count;
    xb.dispose();
    yb.dispose();
  }
  return { loss: lossSum / total, acc: correct / total };
}

/**
 * @param handle wrap 返回的适配器模型
 * @param train {xs, ys} 训练张量
 * @param val   {xs, ys} | null
 */
async function finetune(opts) {
  const {
    handle, train, val, steps, epochs, batchSize, lr, minLr, warmup,
    l2, clipNorm, auxWeight, classes, seed, log, onStep,
  } = opts;
  const model = handle.model;
  const vars = model.trainableWeights.map((w) => w.val);
  if (!vars.length) throw new Error('没有可训练变量：请检查目标层是否匹配');
  const optimizer = tf.train.adam(lr);
  // LoRA+：B 组使用 lr × ratio（mLoRA 的 loraplus 实现方式）
  const lrRatio = opts.lrRatio || 1;
  // 变量名可能带唯一后缀（同名层重复创建时形如 lora_B_2），正则需容忍
  const isBGroup = (name) => /(?:lora_B|expert\d+_B)(?:_\d+)?$/.test(String(name));
  const groups = { a: [], b: [] };
  vars.forEach((v) => groups[isBGroup(v.name) ? 'b' : 'a'].push(v));
  const useGroups = lrRatio !== 1 && groups.b.length > 0;
  const optimizerB = useGroups ? tf.train.adam(lr * lrRatio) : null;
  const applyGradients = (grads) => {
    if (!useGroups) {
      optimizer.applyGradients(grads);
      return;
    }
    const pick = (list) => {
      const subset = {};
      list.forEach((v) => {
        if (grads[v.name]) subset[v.name] = grads[v.name];
      });
      return subset;
    };
    optimizer.applyGradients(pick(groups.a));
    optimizerB.applyGradients(pick(groups.b));
  };
  const history = [];
  const totalSteps = steps;
  const stepsPerEpoch = Math.max(1, Math.ceil(train.xs.shape[0] / batchSize));
  // steps 是硬上限：样本少时自动多跑几轮，避免 epochs=1 提前结束
  const effectiveEpochs = Math.max(epochs || 1, Math.ceil(totalSteps / stepsPerEpoch));
  let step = 0;
  const started = Date.now();

  for (let epoch = 0; epoch < effectiveEpochs && step < totalSteps; epoch++) {
    const order = shuffleIndices(train.xs.shape[0], (seed || 1) + epoch * 7919);
    for (let start = 0; start < order.length && step < totalSteps; start += batchSize) {
      const idx = order.slice(start, start + batchSize);
      const xb = tf.tidy(() => tf.gather(train.xs, idx));
      const yb = tf.tidy(() => tf.gather(train.ys, idx));

      const { value, grads } = tf.variableGrads(() => {
        const probs = model.apply(xb, { training: true });
        const oh = tf.oneHot(yb, classes);
        let total = tf.neg(tf.mean(tf.sum(tf.mul(oh, tf.log(tf.add(probs, 1e-7))), -1)));
        if (l2 > 0) {
          total = tf.add(total, tf.mul(
            tf.addN(vars.map((v) => tf.sum(tf.square(v)))), l2));
        }
        if (auxWeight > 0) {
          total = tf.add(total, auxLoss(handle, auxWeight));
        }
        return total;
      }, vars);

      // 全局范数裁剪
      if (clipNorm > 0) {
        const keys = Object.keys(grads);
        const norm = tf.tidy(() => tf.sqrt(tf.addN(keys.map((k) => tf.sum(tf.square(grads[k]))))));
        const scale = tf.tidy(() => tf.minimum(
          tf.scalar(1), tf.div(tf.scalar(clipNorm), tf.add(norm, tf.scalar(1e-6)))));
        const factor = scale.dataSync()[0];
        norm.dispose();
        scale.dispose();
        if (factor < 1) {
          keys.forEach((k) => {
            const scaled = tf.tidy(() => tf.mul(grads[k], factor));
            grads[k].dispose();
            grads[k] = scaled;
          });
        }
      }

      const currentLr = lrAt(step + 1, totalSteps, lr, minLr, warmup);
      if (typeof optimizer.learningRate === 'number') optimizer.learningRate = currentLr;
      if (optimizerB && typeof optimizerB.learningRate === 'number') {
        optimizerB.learningRate = currentLr * lrRatio;
      }
      applyGradients(grads);

      const lossValue = value.dataSync()[0];
      const acc = tf.tidy(() => {
        const probs = model.apply(xb, { training: false });
        return tf.mean(tf.cast(
          tf.equal(tf.argMax(probs, -1), tf.cast(yb, 'int32')), 'float32')).dataSync()[0];
      });
      value.dispose();
      Object.keys(grads).forEach((k) => grads[k].dispose());
      xb.dispose();
      yb.dispose();
      step++;

      const record = { step, lr: Number(currentLr.toFixed(6)), loss: lossValue, acc };
      if (val && (step % 10 === 0 || step === totalSteps)) {
        const metrics = await evaluate(model, val, batchSize, classes);
        record.valLoss = metrics.loss;
        record.valAcc = metrics.acc;
      }
      history.push(record);
      if (log) {
        const tail = record.valAcc === undefined ? '' : ` valLoss=${record.valLoss.toFixed(4)} valAcc=${record.valAcc.toFixed(3)}`;
        log(`[step ${step}/${totalSteps}] loss=${lossValue.toFixed(4)} acc=${acc.toFixed(3)} lr=${currentLr.toFixed(5)}${tail}`);
      }
      if (onStep) await onStep(record, model);
      if (step >= totalSteps) break;
    }
  }

  const finalVal = val ? await evaluate(model, val, batchSize, classes) : null;
  return {
    history,
    steps: step,
    seconds: (Date.now() - started) / 1000,
    val: finalVal,
    trainableVars: vars.length,
    trainableParams: vars.reduce((sum, v) => sum + v.size, 0),
    loraPlus: useGroups ? { a: groups.a.length, b: groups.b.length, ratio: lrRatio } : null,
  };
}

module.exports = { finetune, evaluate, lrAt };
