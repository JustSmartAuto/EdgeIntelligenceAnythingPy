// NanoDet-Plus 检测模型（TF.js 复刻）
// 结构对齐 nanodet-plus-m_416.yml：
//   ShuffleNetV2 1.0x (out_stages 2,3,4) -> GhostPAN(96, 4级) -> NanoDetPlusHead(reg_max=7)
//   + SimpleConvHead(aux, GN) 辅助分支（训练用）
const tf = require('@tensorflow/tfjs');
const { GroupNorm, Scale } = require('./detectUtil');

const LEAKY = 0.1;

// PyTorch 式 SAME padding 卷积 + BN + 激活
function convBlock(x, opts) {
  const { outCh, k = 3, stride = 1, groups = 1, bias = false, activation = true, name = '' } = opts;
  const pad = Math.floor(k / 2);
  let y = tf.layers.zeroPadding2d({ padding: [[pad, pad], [pad, pad]], name: `${name}/pad` }).apply(x);
  y = tf.layers.conv2d({
    filters: outCh, kernelSize: [k, k], strides: [stride, stride],
    padding: 'valid', groups, useBias: bias, name: `${name}/conv`,
  }).apply(y);
  y = new GroupNorm({ numGroups: 32, name: `${name}/bn` }).apply(y);
  if (activation) y = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/act` }).apply(y);
  return y;
}

// 深度可分离卷积块（对齐 DepthwiseConvModule）
function dwConvBlock(x, { inCh, outCh, k = 5, stride = 1, activation = true, name = '' }) {
  const pad = Math.floor(k / 2);
  let y = tf.layers.zeroPadding2d({ padding: [[pad, pad], [pad, pad]], name: `${name}/dwpad` }).apply(x);
  y = tf.layers.depthwiseConv2d({
    kernelSize: [k, k], strides: [stride, stride], padding: 'valid',
    useBias: false, name: `${name}/dwconv`,
  }).apply(y);
  y = new GroupNorm({ numGroups: 32, name: `${name}/dwnorm` }).apply(y);
  if (activation) y = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/dwact` }).apply(y);
  y = tf.layers.conv2d({ filters: outCh, kernelSize: 1, strides: 1, padding: 'valid', useBias: false, name: `${name}/pwconv` }).apply(y);
  y = new GroupNorm({ numGroups: 32, name: `${name}/pwnorm` }).apply(y);
  if (activation) y = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/pwact` }).apply(y);
  return y;
}

// ---------- ShuffleNetV2 ----------
// 通道混洗（channelsLast: [n,h,w,c]）
class ChannelShuffle extends tf.layers.Layer {
  constructor(args = {}) {
    super(args);
    this.groups = args.groups == null ? 2 : args.groups;
  }
  computeOutputShape(inputShape) {
    return inputShape.slice();
  }
  call(inputs) {
    const x = Array.isArray(inputs) ? inputs[0] : inputs;
    return tf.tidy(() => {
      const [n, h, w, c] = x.shape;
      const cg = c / this.groups;
      let y = x.reshape([n, h, w, this.groups, cg]);
      y = y.transpose([0, 1, 2, 4, 3]);
      return y.reshape([n, h, w, c]);
    });
  }
  getConfig() {
    const base = super.getConfig();
    return { ...base, groups: this.groups };
  }
  static get className() { return 'ChannelShuffle'; }
}
tf.serialization.registerClass(ChannelShuffle);

// 展平空间维度 [n,h,w,c] -> [n,h*w,c]
class FlattenSpatial extends tf.layers.Layer {
  constructor(args = {}) {
    super(args);
  }
  computeOutputShape(inputShape) {
    return [inputShape[0], inputShape[1] * inputShape[2], inputShape[3]];
  }
  call(inputs) {
    const x = Array.isArray(inputs) ? inputs[0] : inputs;
    return tf.tidy(() => {
      const [n, h, w, c] = x.shape;
      return x.reshape([n, h * w, c]);
    });
  }
  getConfig() {
    return { ...super.getConfig() };
  }
  static get className() { return 'FlattenSpatial'; }
}
tf.serialization.registerClass(FlattenSpatial);

function channelShuffle(x, groups = 2) {
  return new ChannelShuffle({ groups }).apply(x);
}

// 按通道均分（替代 tf.split，兼容 SymbolicTensor，返回两个输出）
class ChannelSplit extends tf.layers.Layer {
  constructor(args = {}) {
    super(args);
    this.numOrSizeSplits = args.numOrSizeSplits == null ? 2 : args.numOrSizeSplits;
    this.axis = args.axis == null ? 3 : args.axis;
  }
  computeOutputShape(inputShape) {
    const out = inputShape.slice();
    out[this.axis] = out[this.axis] / this.numOrSizeSplits;
    return [out, out];
  }
  call(inputs) {
    const x = Array.isArray(inputs) ? inputs[0] : inputs;
    return tf.split(x, this.numOrSizeSplits, this.axis);
  }
  getConfig() {
    const base = super.getConfig();
    return { ...base, numOrSizeSplits: this.numOrSizeSplits, axis: this.axis };
  }
  static get className() { return 'ChannelSplit'; }
}
tf.serialization.registerClass(ChannelSplit);

// ShuffleV2Block，stride=1 或 2
function shuffleBlock(x, { inp, oup, stride, name }) {
  const branchFeatures = oup / 2;
  const isResidual = stride === 1;
  let b1;
  if (stride > 1) {
    b1 = dwConvBlock(x, { inCh: inp, outCh: inp, k: 3, stride, name: `${name}/b1dw` });
    b1 = tf.layers.conv2d({ filters: branchFeatures, kernelSize: 1, padding: 'valid', useBias: false, name: `${name}/b1pw` }).apply(b1);
    b1 = new GroupNorm({ numGroups: 32, name: `${name}/b1bn` }).apply(b1);
    b1 = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/b1act` }).apply(b1);
  }
  let b2;
  if (isResidual) {
    // 拆分通道：x1 保留，x2 送入 branch2
    const [x1, x2] = new ChannelSplit({ numOrSizeSplits: 2, axis: 3, name: `${name}/split` }).apply(x);
    b2 = x2;
    b2 = tf.layers.conv2d({ filters: branchFeatures, kernelSize: 1, padding: 'valid', useBias: false, name: `${name}/b2pw1` }).apply(b2);
    b2 = new GroupNorm({ numGroups: 32, name: `${name}/b2bn1` }).apply(b2);
    b2 = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/b2act1` }).apply(b2);
    b2 = dwConvBlock(b2, { inCh: branchFeatures, outCh: branchFeatures, k: 3, stride: 1, name: `${name}/b2dw` });
    b2 = tf.layers.conv2d({ filters: branchFeatures, kernelSize: 1, padding: 'valid', useBias: false, name: `${name}/b2pw2` }).apply(b2);
    b2 = new GroupNorm({ numGroups: 32, name: `${name}/b2bn2` }).apply(b2);
    b2 = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/b2act2` }).apply(b2);
    const out = tf.layers.concatenate({ axis: 3, name: `${name}/cat` }).apply([x1, b2]);
    return channelShuffle(out, 2);
  }
  // stride > 1
  b2 = tf.layers.conv2d({ filters: branchFeatures, kernelSize: 1, padding: 'valid', useBias: false, name: `${name}/b2pw1` }).apply(x);
  b2 = new GroupNorm({ numGroups: 32, name: `${name}/b2bn1` }).apply(b2);
  b2 = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/b2act1` }).apply(b2);
  b2 = dwConvBlock(b2, { inCh: branchFeatures, outCh: branchFeatures, k: 3, stride, name: `${name}/b2dw` });
  b2 = tf.layers.conv2d({ filters: branchFeatures, kernelSize: 1, padding: 'valid', useBias: false, name: `${name}/b2pw2` }).apply(b2);
  b2 = new GroupNorm({ numGroups: 32, name: `${name}/b2bn2` }).apply(b2);
  b2 = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/b2act2` }).apply(b2);
  const out = tf.layers.concatenate({ axis: 3, name: `${name}/cat` }).apply([b1, b2]);
  return channelShuffle(out, 2);
}

function buildShuffleNetV2(input, cfg) {
  const stages = { 2: [4, 116], 3: [8, 232], 4: [4, 464] };
  let x = convBlock(input, { outCh: 24, k: 3, stride: 2, name: 'backbone/conv1' });
  x = tf.layers.maxPooling2d({ poolSize: [3, 3], strides: [2, 2], padding: 'same', name: 'backbone/maxpool' }).apply(x);
  const outs = [];
  let inCh = 24;
  for (const s of [2, 3, 4]) {
    const [repeats, outCh] = stages[s];
    x = shuffleBlock(x, { inp: inCh, oup: outCh, stride: 2, name: `backbone/stage${s}/block0` });
    for (let i = 1; i < repeats; i++) {
      x = shuffleBlock(x, { inp: outCh, oup: outCh, stride: 1, name: `backbone/stage${s}/block${i}` });
    }
    inCh = outCh;
    outs.push(x);
  }
  return outs; // [c2(1/8,116), c3(1/16,232), c4(1/32,464)]
}

// ---------- Ghost 模块 ----------
function ghostModule(x, { inp, oup, k = 1, ratio = 2, dwSize = 3, stride = 1, activation = true, name }) {
  const initCh = Math.ceil(oup / ratio);
  const newCh = initCh * (ratio - 1);
  let x1 = tf.layers.conv2d({ filters: initCh, kernelSize: [k, k], strides: [stride, stride], padding: 'same', useBias: false, name: `${name}/pw1` }).apply(x);
  x1 = new GroupNorm({ numGroups: 32, name: `${name}/bn1` }).apply(x1);
  if (activation) x1 = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/act1` }).apply(x1);
  let x2 = tf.layers.depthwiseConv2d({ kernelSize: [dwSize, dwSize], strides: [1, 1], padding: 'same', useBias: false, name: `${name}/dw` }).apply(x1);
  x2 = new GroupNorm({ numGroups: 32, name: `${name}/bn2` }).apply(x2);
  if (activation) x2 = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/act2` }).apply(x2);
  return tf.layers.concatenate({ axis: 3, name: `${name}/cat` }).apply([x1, x2]);
}

function ghostBottleneck(x, { inChs, midChs, outChs, dwKernelSize = 5, stride = 1, name }) {
  let y = ghostModule(x, { inp: inChs, oup: midChs, k: 1, name: `${name}/ghost1` });
  if (stride > 1) {
    y = tf.layers.depthwiseConv2d({ kernelSize: [dwKernelSize, dwKernelSize], strides: [stride, stride], padding: 'same', useBias: false, name: `${name}/dwconv` }).apply(y);
    y = new GroupNorm({ numGroups: 32, name: `${name}/dwbn` }).apply(y);
  }
  y = ghostModule(y, { inp: midChs, oup: outChs, k: 1, activation: false, name: `${name}/ghost2` });
  // shortcut
  let residual = x;
  if (!(inChs === outChs && stride === 1)) {
    residual = tf.layers.depthwiseConv2d({ kernelSize: [dwKernelSize, dwKernelSize], strides: [stride, stride], padding: 'same', useBias: false, name: `${name}/sc/dw` }).apply(residual);
    residual = new GroupNorm({ numGroups: 32, name: `${name}/sc/bn1` }).apply(residual);
    residual = tf.layers.conv2d({ filters: outChs, kernelSize: 1, padding: 'valid', useBias: false, name: `${name}/sc/pw` }).apply(residual);
    residual = new GroupNorm({ numGroups: 32, name: `${name}/sc/bn2` }).apply(residual);
  }
  return tf.layers.add({ name: `${name}/add` }).apply([y, residual]);
}
// ---------- GhostPAN ----------
function ghostBlocks(x, { inCh, outCh, kernelSize = 5, numBlocks = 1, useRes = false, name }) {
  let y = x;
  if (useRes) y = convBlock(y, { outCh, k: 1, name: `${name}/reduce` });
  let out = x;
  for (let i = 0; i < numBlocks; i++) {
    out = ghostBottleneck(out, { inChs: i === 0 ? inCh : outCh, midChs: outCh, outChs: outCh, dwKernelSize: kernelSize, stride: 1, name: `${name}/b${i}` });
  }
  if (useRes) return tf.layers.add().apply([out, y]);
  return out;
}

function buildGhostPAN(inputs, cfg, tag = 'fpn') {
  const { inChannels, outChannels, kernelSize, numExtraLevel, useDepthwise } = cfg;
  const reduced = inputs.map((x, i) => convBlock(x, { outCh: outChannels, k: 1, name: `${tag}/reduce${i}` }));
  // top-down
  const innerOuts = [reduced[reduced.length - 1]];
  for (let idx = reduced.length - 1; idx > 0; idx--) {
    const featHigh = innerOuts[0];
    const featLow = reduced[idx - 1];
    const up = tf.layers.upSampling2d({ size: [2, 2], name: `${tag}/up${idx}` }).apply(featHigh);
    const merged = tf.layers.concatenate({ axis: 3, name: `${tag}/tdcat${idx}` }).apply([up, featLow]);
    const blockIdx = reduced.length - 1 - idx;
    innerOuts.unshift(ghostBlocks(merged, { inCh: outChannels * 2, outCh: outChannels, kernelSize, name: `${tag}/td${blockIdx}` }));
  }
  // bottom-up
  const outs = [innerOuts[0]];
  for (let idx = 0; idx < reduced.length - 1; idx++) {
    const featLow = outs[outs.length - 1];
    const featHigh = innerOuts[idx + 1];
    const down = dwConvBlock(featLow, { inCh: outChannels, outCh: outChannels, k: kernelSize, stride: 2, name: `${tag}/down${idx}` });
    const merged = tf.layers.concatenate({ axis: 3, name: `${tag}/bucat${idx}` }).apply([down, featHigh]);
    outs.push(ghostBlocks(merged, { inCh: outChannels * 2, outCh: outChannels, kernelSize, name: `${tag}/bu${idx}` }));
  }
  // extra levels
  for (let i = 0; i < numExtraLevel; i++) {
    const extraIn = dwConvBlock(reduced[reduced.length - 1], { inCh: outChannels, outCh: outChannels, k: kernelSize, stride: 2, name: `${tag}/extraIn${i}` });
    const extraOut = dwConvBlock(outs[outs.length - 1], { inCh: outChannels, outCh: outChannels, k: kernelSize, stride: 2, name: `${tag}/extraOut${i}` });
    outs.push(tf.layers.add({ name: `${tag}/extraAdd${i}` }).apply([extraIn, extraOut]));
  }
  return outs;
}

// ---------- NanoDetPlusHead ----------
// variant:
//   'shared'       cls 与 reg 共用一个 dwConv 塔（旧行为，保留兼容）
//   'split'        cls / reg 各自独立 dwConv 塔（对齐 Python NanoDetPlusHead 的
//                   cls_convs 单塔输出 cls+reg 通道；此处按任务拆塔以避免相互干扰）
//   'split_lowbias' 同 split，且预测卷积 bias 初始化为 -4.595（对齐 Python
//                   init_weights 的 bias_cls=-4.595，初始置信度约 0.01）
function nanodetPlusHead(inputs, cfg, tag, variant = 'shared') {
  const { numClasses, featChannels, stackedConvs, kernelSize, strides, regMax } = cfg;
  const split = variant !== 'shared';
  const lowBias = variant === 'split_lowbias';
  const flatParts = [];
  inputs.forEach((feat, i) => {
    let clsFeat = feat;
    let regFeat = feat;
    for (let c = 0; c < stackedConvs; c++) {
      const inC = c === 0 ? cfg.inputChannel : featChannels;
      clsFeat = dwConvBlock(clsFeat, { inCh: inC, outCh: featChannels, k: kernelSize, stride: 1, name: `${tag}/cls${i}_conv${c}` });
      if (split) regFeat = dwConvBlock(regFeat, { inCh: inC, outCh: featChannels, k: kernelSize, stride: 1, name: `${tag}/reg${i}_conv${c}` });
    }
    const clsCh = numClasses;
    const regCh = 4 * (regMax + 1);
    const biasInit = lowBias ? tf.initializers.constant({ value: -4.595 }) : undefined;
    const mkPred = (name, filters) => tf.layers.conv2d({
      filters, kernelSize: 1, padding: 'valid', useBias: true,
      biasInitializer: biasInit, name,
    });
    let y;
    if (split) {
      const clsOut = mkPred(`${tag}/cls${i}/pred`, clsCh).apply(clsFeat); // [n,h,w,C]
      const regOut = mkPred(`${tag}/reg${i}/pred`, regCh).apply(regFeat); // [n,h,w,4*(regMax+1)]
      y = tf.layers.concatenate({ axis: 3, name: `${tag}/cat${i}` }).apply([clsOut, regOut]);
    } else {
      y = mkPred(`${tag}/cls${i}/pred`, clsCh + regCh).apply(clsFeat);
    }
    y = new FlattenSpatial({ name: `${tag}/cls${i}/flat` }).apply(y);
    flatParts.push(y);
  });
  return tf.layers.concatenate({ axis: 1, name: `${tag}/merge` }).apply(flatParts);
}

// ---------- SimpleConvHead（辅助） ----------
function simpleConvHead(inputs, cfg, tag) {
  const { numClasses, featChannels, stackedConvs, strides, regMax } = cfg;
  const flatParts = [];
  inputs.forEach((feat, i) => {
    const [n, h, w, c0] = feat.shape;
    let clsFeat = feat;
    let regFeat = feat;
    for (let c = 0; c < stackedConvs; c++) {
      const inC = c === 0 ? cfg.inputChannel : featChannels;
      clsFeat = convBlockGN(clsFeat, { inCh: inC, outCh: featChannels, k: 3, name: `${tag}/cls${i}_conv${c}` });
      regFeat = convBlockGN(regFeat, { inCh: inC, outCh: featChannels, k: 3, name: `${tag}/reg${i}_conv${c}` });
    }
    const clsScore = tf.layers.conv2d({ filters: numClasses, kernelSize: 3, padding: 'same', useBias: true, name: `${tag}/cls${i}/score` }).apply(clsFeat);
    let bboxPred = tf.layers.conv2d({ filters: 4 * (regMax + 1), kernelSize: 3, padding: 'same', useBias: true, name: `${tag}/reg${i}/pred` }).apply(regFeat);
    bboxPred = new Scale({ scale: 1.0, name: `${tag}/reg${i}/scale` }).apply(bboxPred);
    const merged = tf.layers.concatenate({ axis: 3, name: `${tag}/cat${i}` }).apply([clsScore, bboxPred]);
    const hw = merged.shape[1] * merged.shape[2];
    flatParts.push(new FlattenSpatial({ name: `${tag}/flat${i}` }).apply(merged));
  });
  return tf.layers.concatenate({ axis: 1, name: `${tag}/merge` }).apply(flatParts);
}

function convBlockGN(x, { inCh, outCh, k = 3, name }) {
  let y = tf.layers.conv2d({ filters: outCh, kernelSize: [k, k], padding: 'same', useBias: false, name: `${name}/conv` }).apply(x);
  y = new GroupNorm({ numGroups: 32, name: `${name}/gn` }).apply(y);
  y = tf.layers.leakyReLU({ alpha: LEAKY, name: `${name}/act` }).apply(y);
  return y;
}

// ---------- 构建完整模型 ----------
function buildNanoDetPlus(config, { forTraining = true, variant = 'shared' } = {}) {
  const input = tf.input({ shape: [config.inputSize, config.inputSize, config.channels], name: 'image' });
  const backboneOuts = buildShuffleNetV2(input, config.backbone);
  const fpnOuts = buildGhostPAN(backboneOuts, { ...config.fpn, outChannels: config.fpn.outChannels }, 'fpn');
  const headOut = nanodetPlusHead(fpnOuts, { ...config.head, numClasses: config.numClasses, inputChannel: config.fpn.outChannels }, 'head', variant);
  const outputs = [headOut];
  if (forTraining) {
    // 辅助分支：aux_fpn 复用同一结构（独立权重），输入 backbone 特征 detach 版本
    const auxFpnOuts = buildGhostPAN(backboneOuts, { ...config.fpn, outChannels: config.fpn.outChannels }, 'auxfpn');
    const dual = fpnOuts.map((f, i) => tf.layers.concatenate({ axis: 3, name: `aux/dual${i}` }).apply([f, auxFpnOuts[i]]));
    const auxOut = simpleConvHead(dual, { ...config.auxHead, numClasses: config.numClasses }, 'aux');
    outputs.push(auxOut);
  }
  const model = tf.model({ inputs: input, outputs: outputs, name: 'nanodet_plus' });
  return { model, backboneOuts, fpnOuts, headOut, outputs };
}

module.exports = {
  buildNanoDetPlus,
  buildShuffleNetV2,
  buildGhostPAN,
  nanodetPlusHead,
  simpleConvHead,
  channelShuffle,
  ghostModule,
  ghostBottleneck,
  convBlock,
  dwConvBlock,
  convBlockGN,
};
