'use strict';

const tf = require('../runtime/tf');

/** SiLU/Swish: x * sigmoid(x)。 */
function silu(x) {
  return tf.tidy(() => tf.mul(x, tf.sigmoid(x)));
}

/** 门控激活：silu(gate) * up。 */
function siluMul(gate, up) {
  return tf.tidy(() => {
    if (gate.shape.length !== up.shape.length) throw new Error('gate/up rank mismatch');
    for (let i = 0; i < gate.shape.length; i++) {
      if (gate.shape[i] !== up.shape[i]) throw new Error(`gate/up shape mismatch at dim ${i}`);
    }
    return tf.mul(tf.mul(gate, tf.sigmoid(gate)), up);
  });
}

/** 单输入按最后一维一分为二，再做 SiluAndMul（SwiGLU 常用形式）。 */
function splitSiluMul(x, axis = -1) {
  return tf.tidy(() => {
    const rank = x.shape.length;
    const dim = axis < 0 ? rank + axis : axis;
    if (x.shape[dim] % 2 !== 0) throw new Error('split dimension must be even');
    const parts = tf.split(x, 2, dim);
    return siluMul(parts[0], parts[1]);
  });
}

module.exports = { silu, siluMul, splitSiluMul };
