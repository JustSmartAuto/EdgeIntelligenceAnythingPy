/**
 * rembg ONNX 子集图执行器（TF.js / NHWC）。
 *
 * 只覆盖 rembg 分割模型实际用到的算子：Conv、Relu、Sigmoid、Add、Concat、
 * MaxPool、Resize。图与权重由 tools/convert_onnx.py 生成，卷积权重已转成
 * [kh, kw, in, out]，Concat 轴已改成通道维，因此这里全程 NHWC。
 *
 * 显存管理：按引用计数释放中间张量。u2net 在 320x320 下中间特征最大
 * 512x10x10 到 64x320x320，不释放会很快耗尽 WebGL 显存。
 */

/* global tf */

function resolveTf(tfModule) {
  if (tfModule) return tfModule;
  if (typeof globalThis !== 'undefined' && globalThis.tf) return globalThis.tf;
  // eslint-disable-next-line global-require
  return require('@tensorflow/tfjs');
}

class ConvPlan {
  constructor(node) {
    this.node = node;
    const k = node.kernel;
    const s = node.strides;
    const d = node.dilations;
    const pads = node.pads; // [top, left, bottom, right]
    this.stride = s[1];
    this.dilation = d[1];
    this.kernel = k;
    // PyTorch 导出的 3x3 pad=1、dilation=1 属于对称填充，可直接用 same。
    const symmetric =
      pads[0] === pads[2] && pads[1] === pads[3] &&
      pads[0] === Math.floor(((k[0] - 1) * d[0]) / 2) &&
      pads[1] === Math.floor(((k[1] - 1) * d[1]) / 2);
    this.same = symmetric;
    this.pads = pads;
  }
}

class GraphModel {
  /**
   * @param {object} graph graph.json 内容
   * @param {object} manifest manifest.json 内容
   * @param {ArrayBuffer|Float32Array} weights weights.bin
   * @param {object} [tfModule] 显式注入的 tf 命名空间
   */
  constructor(graph, manifest, weights, tfModule) {
    this.tf = resolveTf(tfModule);
    this.graph = graph;
    this.manifest = manifest;
    this.rawWeights = weights instanceof Float32Array ? weights : new Float32Array(weights);
    this.weightCache = new Map();
    this.plans = new Map();

    for (const node of graph.nodes) {
      if (node.op === 'Conv') this.plans.set(node.name, new ConvPlan(node));
    }

    this.entryByName = new Map(manifest.entries.map((e) => [e.name, e]));
    this.inputName = graph.input.name;
    this.outputNames = graph.outputs.map((o) => o.name);
    this.outputSet = new Set(this.outputNames);
    // 打开后逐节点校验实际输出形状与 graph.json 记录是否一致，
    // 转换器与执行器一旦对不上会立即报错，而不是等到下游 Concat 炸掉。
    this.strictShapes = true;
    // 调试用：列在这里的中间张量不会在引用计数归零时释放，并随结果返回。
    this.captureNames = new Set();
  }

  /** 浏览器：从目录加载三个文件；Node：传本地路径前缀亦可（由调用方读入）。 */
  static async fromPieces(graph, manifest, weightsBuffer, tfModule) {
    return new GraphModel(graph, manifest, weightsBuffer, tfModule);
  }

  weight(name) {
    const cached = this.weightCache.get(name);
    if (cached) return cached;
    const entry = this.entryByName.get(name);
    if (!entry) throw new Error(`权重缺失：${name}`);
    const slice = this.rawWeights.subarray(entry.offset / 4, entry.offset / 4 + entry.count);
    const tensor = this.tf.tensor(slice, entry.shape);
    this.weightCache.set(name, tensor);
    return tensor;
  }

  /** 释放缓存权重（浏览器端切换模型时调用）。 */
  dispose() {
    for (const t of this.weightCache.values()) t.dispose();
    this.weightCache.clear();
  }

  /**
   * 执行整图。
   * @param {object} inputTensor 形状 [1, H, W, 3] 的 tf.Tensor4D
   * @returns {Object<string, object>} 输出名 -> tf.Tensor（调用方负责释放）
   */
  run(inputTensor) {
    const tf = this.tf;
    const tensors = new Map();
    const remaining = new Map();

    const bump = (name) => {
      if (name == null) return;
      remaining.set(name, (remaining.get(name) || 0) + 1);
    };
    for (const node of this.graph.nodes) {
      for (const i of node.inputs) bump(i);
    }

    tensors.set(this.inputName, inputTensor);

    const consume = (name) => {
      if (name == null) return;
      const left = (remaining.get(name) || 0) - 1;
      remaining.set(name, left);
      if (left <= 0 && !this.outputSet.has(name) && !this.captureNames.has(name)) {
        const t = tensors.get(name);
        if (t) {
          t.dispose();
          tensors.delete(name);
        }
      }
    };

    for (const node of this.graph.nodes) {
      const args = node.inputs.map((n) => {
        const t = tensors.get(n);
        if (!t) throw new Error(`节点 ${node.name} 取不到输入 ${n}`);
        return t;
      });
      const out = this.execNode(node, args);
      if (this.strictShapes && node.shape) {
        const actual = out.shape;
        const expected = node.shape;
        let ok = actual.length === expected.length;
        if (ok) {
          for (let i = 0; i < expected.length; i += 1) {
            if (expected[i] >= 0 && expected[i] !== actual[i]) { ok = false; break; }
          }
        }
        if (!ok) {
          out.dispose();
          throw new Error(
            `节点 ${node.name}（${node.op}）输出形状 ${actual} 与转换时记录的 ${expected} 不一致`,
          );
        }
      }
      tensors.set(node.output, out);
      for (const n of node.inputs) consume(n);
    }

    const result = {};
    for (const name of this.outputNames) {
      const t = tensors.get(name);
      if (!t) throw new Error(`缺少输出 ${name}`);
      result[name] = t;
    }
    for (const name of this.captureNames) {
      const t = tensors.get(name);
      if (t) result[name] = t;
    }
    // 清理未被引用的中间张量
    for (const [name, t] of tensors) {
      if (!this.outputSet.has(name) && !this.captureNames.has(name) && t !== inputTensor) {
        t.dispose();
      }
    }
    return result;
  }

  execNode(node, args) {
    const tf = this.tf;
    switch (node.op) {
      case 'Conv': {
        const plan = this.plans.get(node.name);
        const w = this.weight(node.weight);
        let x = args[0];
        let padded = x;
        if (!plan.same) {
          const [pt, pl, pb, pr] = plan.pads;
          if (pt || pl || pb || pr) {
            padded = tf.pad(x, [[0, 0], [pt, pb], [pl, pr], [0, 0]]);
          }
        }
        const conv = tf.conv2d(
          padded,
          w,
          [1, plan.stride, plan.stride, 1],
          plan.same ? 'same' : 'valid',
          'NHWC',
          [plan.dilation, plan.dilation],
        );
        if (padded !== x) padded.dispose();
        if (node.bias) {
          const b = this.weight(node.bias);
          const shaped = tf.reshape(b, [1, 1, 1, b.shape[0]]);
          const out = tf.add(conv, shaped);
          conv.dispose();
          shaped.dispose();
          return out;
        }
        return conv;
      }
      case 'Relu':
        return tf.relu(args[0]);
      case 'Sigmoid':
        return tf.sigmoid(args[0]);
      case 'Add':
        return tf.add(args[0], args[1]);
      case 'Concat':
        return tf.concat(args, node.axis != null ? node.axis : 3);
      case 'MaxPool': {
        const k = node.kernel[0];
        const s = node.strides[0];
        return tf.maxPool(args[0], [k, k], [s, s], 'valid');
      }
      case 'Resize': {
        // 目标尺寸在转换时已按 ONNX 的形状脚手架求值，不能假设固定 2 倍：
        // RSU 内部有若干 Resize 是对齐到另一路特征图尺寸的。
        //
        // 第 4 个参数 halfPixelCenters 必须显式传 true：tfjs 默认是 false，
        // 采样点取 dst * in/out，比 PyTorch 的 pytorch_half_pixel
        // （(dst+0.5) * in/out - 0.5）整体偏半个像素。不传的话每经过一次
        // Resize 就积累一点错位，实测首个 Resize 就有 0.6 的最大偏差。
        const [, targetH, targetW] = node.shape;
        return tf.image.resizeBilinear(args[0], [targetH, targetW], false, true);
      }
      default:
        throw new Error(`未实现的算子：${node.op}（节点 ${node.name}）`);
    }
  }
}

module.exports = { GraphModel, ConvPlan };
