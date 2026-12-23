'use strict';

const tf = require('../runtime/tf');

/** Huber / L1 / MSE 特征蒸馏损失（逐元素归约到标量）。 */
function featureLoss(student, teacher, { loss = 'huber', delta = 1.0 } = {}) {
  return tf.tidy(() => {
    const diff = tf.sub(student, teacher);
    if (loss === 'mse') return tf.mean(tf.square(diff));
    if (loss === 'l1') return tf.mean(tf.abs(diff));
    if (loss === 'huber') {
      const abs = tf.abs(diff);
      const quadratic = tf.minimum(abs, delta);
      const linear = tf.sub(abs, quadratic);
      return tf.mean(tf.add(tf.mul(0.5, tf.square(quadratic)), tf.mul(delta, linear)));
    }
    throw new Error(`unknown distillation loss: ${loss}`);
  });
}

/**
 * 执行一步无标签特征蒸馏。
 * studentForward/teacherForward 返回同形状特征；teacher 应为冻结函数。
 */
function distillStep({
  inputs,
  studentForward,
  teacherForward,
  variables,
  optimizer,
  loss = 'huber',
  delta = 1.0,
}) {
  let studentFeatures;
  let teacherFeatures;
  try {
    const { value, grads } = tf.variableGrads(() => {
      studentFeatures = studentForward(inputs);
      teacherFeatures = teacherForward(inputs);
      return featureLoss(studentFeatures, teacherFeatures, { loss, delta });
    }, variables);
    optimizer.applyGradients(grads);
    const lossValue = value.dataSync()[0];
    value.dispose();
    Object.values(grads).forEach((g) => g.dispose());
    return lossValue;
  } finally {
    if (studentFeatures) studentFeatures.dispose();
    if (teacherFeatures) teacherFeatures.dispose();
  }
}

/** 多步蒸馏，返回损失曲线。 */
function distill({
  inputs,
  studentForward,
  teacherForward,
  variables,
  optimizer,
  steps = 100,
  loss = 'huber',
  delta = 1.0,
}) {
  const history = [];
  for (let step = 0; step < steps; step++) {
    history.push(distillStep({ inputs, studentForward, teacherForward, variables, optimizer, loss, delta }));
  }
  return history;
}

module.exports = { featureLoss, distillStep, distill };
