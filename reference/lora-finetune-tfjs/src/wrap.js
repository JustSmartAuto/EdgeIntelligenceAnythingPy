// 把普通 tf.LayersModel 包装成 LoRA / mLoRA 可训练模型。
// chain：逐层重建单链模型，在目标层旁挂低秩分支（可精确合并）。
// head ：冻结整个基座，只在池化特征后接低秩瓶颈 + 分类头（适用于任意结构）。
'use strict';
const tf = (typeof window !== 'undefined' && window.tf) || require('@tensorflow/tfjs');
const { LoRALinear, LoRAConv2D, MLoRALinear } = require('./lora');

const LAYER_FACTORY = {
  Dense: 'dense',
  Conv2D: 'conv2d',
  Conv1D: 'conv1d',
  Flatten: 'flatten',
  Dropout: 'dropout',
  Activation: 'activation',
  Reshape: 'reshape',
  MaxPooling2D: 'maxPooling2d',
  AveragePooling2D: 'averagePooling2d',
  GlobalAveragePooling2D: 'globalAveragePooling2d',
  GlobalMaxPooling2D: 'globalMaxPooling2d',
  BatchNormalization: 'batchNormalization',
  ZeroPadding2D: 'zeroPadding2d',
  UpSampling2D: 'upSampling2d',
};

function factoryFor(className) {
  const key = LAYER_FACTORY[className];
  if (!key || typeof tf.layers[key] !== 'function') {
    throw new Error(`chain 模式不支持层 ${className}，请改用 --mode head`);
  }
  return (cfg) => tf.layers[key](cfg);
}

function cleanConfig(config) {
  const cfg = Object.assign({}, config);
  delete cfg.batchInputShape;
  delete cfg.inputShape;
  delete cfg.inputDtype;
  delete cfg.batchSize;
  return cfg;
}

// 单链判定：每层只有一个入边，且入边只来自一个上层
function isChainModel(model) {
  if (model.inputs.length !== 1 || model.outputs.length !== 1) return false;
  return model.layers.every((layer) => {
    if (layer.getClassName() === 'InputLayer') return true;
    const nodes = layer.inboundNodes || [];
    return nodes.length === 1 && nodes[0].inboundLayers.length === 1;
  });
}

function matchesTarget(layer, targets) {
  const className = layer.getClassName().toLowerCase();
  const name = String(layer.name).toLowerCase();
  return targets.some((target) => {
    const t = String(target).toLowerCase();
    if (t === 'all') return className === 'dense' || className === 'conv2d';
    return className === t || name.includes(t);
  });
}

/**
 * chain 模式：重建单链模型并插入 LoRA 分支。
 * @returns {{model, entries, mode, inputShape, baseModel, trainableCount}}
 */
function wrapChain(baseModel, opts = {}) {
  if (!isChainModel(baseModel)) {
    throw new Error('基座不是单链结构，无法在层间注入；请使用 --mode head');
  }
  const rank = opts.rank || 8;
  const alpha = opts.alpha === undefined ? rank * 2 : opts.alpha;
  const experts = Math.max(1, opts.experts || 1);
  const targets = opts.targets && opts.targets.length ? opts.targets : ['dense'];
  const seed = opts.seed || 1337;
  const variant = opts.variant || 'lora';
  if (variant !== 'lora' && variant !== 'mlora' && experts > 1) {
    throw new Error('DoRA / VeRA 不支持多专家，请将 --experts 设为 1');
  }

  const inputShape = baseModel.inputs[0].shape.slice(1);
  const input = tf.input({ shape: inputShape, name: 'lora_input' });
  const entries = [];
  let x = input;

  for (const layer of baseModel.layers) {
    const className = layer.getClassName();
    if (className === 'InputLayer') continue;

    const src = cleanConfig(layer.getConfig());
    const activation = src.activation;
    const target = matchesTarget(layer, targets) && (className === 'Dense' || className === 'Conv2D');
    const layerCfg = Object.assign(src, {
      name: `base_${layer.name}`,
      trainable: false,
    });
    // 激活必须移出目标层，否则合并后无法还原 W' = W + BA
    if (target && activation && activation !== 'linear') layerCfg.activation = 'linear';

    const clone = factoryFor(className)(layerCfg);
    let y = clone.apply(x);
    clone.setWeights(layer.getWeights());

    if (target) {
      const inDim = layer.input.shape[layer.input.shape.length - 1];
      const outDim = className === 'Dense' ? src.units : src.filters;
      const isDense = className === 'Dense';
      if (!isDense && variant !== 'lora') {
        throw new Error(`${variant} 仅支持 Dense 目标层，卷积请使用 variant=lora`);
      }
      const loraName = `lora_${layer.name}`;
      const loraOpts = {
        rank, alpha, outDim, inputDim: inDim, seed, trainable: true,
        dropout: opts.dropout || 0,
        init: opts.init || 'uniform',
        rsLora: !!opts.rsLora,
      };
      const lora = isDense
        ? (experts > 1
          ? new MLoRALinear(Object.assign({}, loraOpts, {
            name: loraName, experts, topK: opts.topK || 0,
            temperature: opts.temperature || 1,
          }))
          : new LoRALinear(Object.assign({}, loraOpts, {
            name: loraName,
            variant,
            dInitial: opts.dInitial,
            // DoRA 需要基座权重做幅值分解
            baseWeight: variant === 'dora' ? layer.getWeights()[0] : null,
          })))
        : new LoRAConv2D(Object.assign({}, loraOpts, { name: loraName }));
      const delta = lora.apply(x);
      y = tf.layers.add({ name: `add_${layer.name}` }).apply([y, delta]);
      entries.push({
        name: layer.name,
        kind: className === 'Dense' ? 'dense' : 'conv2d',
        layer: lora,
        inDim,
        outDim,
        experts: className === 'Dense' ? experts : 1,
      });
      if (activation && activation !== 'linear') {
        y = tf.layers.activation({ activation, name: `act_${layer.name}` }).apply(y);
      }
    }
    x = y;
  }

  const model = tf.model({ inputs: input, outputs: x, name: 'lora_adapted' });
  return {
    model,
    entries,
    mode: 'chain',
    inputShape,
    baseModel,
    trainableCount: model.trainableWeights.reduce((sum, w) => sum + w.val.size, 0),
  };
}

/**
 * head 模式：冻结任意基座，接低秩瓶颈 + 分类头。
 * 适配器是新增头部，不修改基座权重；导出时折叠为普通 Dense。
 */
function wrapHead(baseModel, opts = {}) {
  const rank = opts.rank || 8;
  const alpha = opts.alpha === undefined ? rank * 2 : opts.alpha;
  const classes = opts.classes || baseModel.outputs[0].shape[1] || 2;
  const seed = opts.seed || 1337;

  baseModel.layers.forEach((layer) => { layer.trainable = false; });
  baseModel.trainable = false;

  const inputShape = baseModel.inputs[0].shape.slice(1);
  const input = tf.input({ shape: inputShape, name: 'lora_head_input' });
  let features = baseModel.apply(input);
  if (features.shape.length === 4) {
    features = tf.layers.globalAveragePooling2d({ name: 'head_pool' }).apply(features);
  } else if (features.shape.length === 3) {
    features = tf.layers.globalAveragePooling1d({ name: 'head_pool' }).apply(features);
  }
  const inDim = features.shape[features.shape.length - 1];

  const bottleneck = new LoRALinear({
    name: 'head_lora', rank, alpha, outDim: rank, inputDim: inDim, seed, trainable: true,
  });
  const z = bottleneck.apply(features);
  const out = tf.layers.dense({
    units: classes, activation: 'softmax', name: 'head_out', trainable: true,
  }).apply(z);

  const model = tf.model({ inputs: input, outputs: out, name: 'lora_head' });
  return {
    model,
    entries: [{ name: 'head_lora', kind: 'head', layer: bottleneck, inDim, outDim: rank, experts: 1 }],
    headOut: model.getLayer('head_out'),
    mode: 'head',
    inputShape,
    baseModel,
    trainableCount: model.trainableWeights.reduce((sum, w) => sum + w.val.size, 0),
  };
}

function trainableVariables(model) {
  return model.trainableWeights.map((w) => w.val);
}

// 收集 mLoRA 的负载均衡损失（普通 LoRA 返回 0）
function auxLoss(handle, weight) {
  if (!weight) return tf.scalar(0);
  const terms = handle.entries
    .filter((e) => typeof e.layer.loadBalanceLoss === 'function')
    .map((e) => e.layer.loadBalanceLoss());
  if (!terms.length) return tf.scalar(0);
  return tf.mul(terms.length === 1 ? terms[0] : tf.addN(terms), weight);
}

module.exports = {
  wrapChain,
  wrapHead,
  isChainModel,
  trainableVariables,
  auxLoss,
  matchesTarget,
  LAYER_FACTORY,
};
