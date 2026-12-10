const tf = require('@tensorflow/tfjs');
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = tf.sequential();
  model.add(tf.layers.dense({ units: 8, inputShape: [4] }));
  model.add(tf.layers.batchNormalization());
  model.add(tf.layers.dense({ units: 2 }));
  const x = tf.randomNormal([16, 4]);
  const y = tf.randomNormal([16, 2]);
  const opt = tf.train.adam(0.01);
  const bn = model.layers[1];
  const mm0 = bn.getWeights()[2].dataSync().slice();
  const mv0 = bn.getWeights()[3].dataSync().slice();
  for (let s = 0; s < 5; s++) {
    const lg = tf.variableGrads(() => tf.losses.meanSquaredError(y, model.apply(x, { training: true })));
    opt.applyGradients(lg.grads);
  }
  const mm1 = bn.getWeights()[2].dataSync();
  const mv1 = bn.getWeights()[3].dataSync();
  let dmm=0, dmv=0;
  for (let i=0;i<mm0.length;i++){dmm=Math.max(dmm,Math.abs(mm0[i]-mm1[i])); dmv=Math.max(dmv,Math.abs(mv0[i]-mv1[i]));}
  console.log('apply(training:true) 后 BN moving_mean 变化:', dmm.toFixed(6));
  console.log('apply(training:true) 后 BN moving_variance 变化:', dmv.toFixed(6));
})();
