const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage, listSamples, mulberry32 } = require('./src/dataset');
const { buildNanoDetPlus } = require('./src/nanodet');
require('./src/nanodet');

function preprocess(decoded, size) {
  const { width: sw, height: sh, data } = decoded;
  const out = new Float32Array(size*size*3);
  for (let y=0;y<size;y++){
    const fy=(y+0.5)*(sh/size)-0.5;
    const sy0=Math.max(0,Math.min(sh-1,Math.floor(fy))), sy1=Math.max(0,Math.min(sh-1,sy0+1));
    const wy=Math.max(0,Math.min(1,fy-sy0));
    for (let x=0;x<size;x++){
      const fx=(x+0.5)*(sw/size)-0.5;
      const sx0=Math.max(0,Math.min(sw-1,Math.floor(fx))), sx1=Math.max(0,Math.min(sw-1,sx0+1));
      const wx=Math.max(0,Math.min(1,fx-sx0));
      const i=(y*size+x)*3;
      for (let c=0;c<3;c++){
        const p00=data[(sy0*sw+sx0)*4+c], p10=data[(sy0*sw+sx1)*4+c];
        const p01=data[(sy1*sw+sx0)*4+c], p11=data[(sy1*sw+sx1)*4+c];
        out[i+c]=((p00*(1-wx)+p10*wx)*(1-wy)+(p01*(1-wx)+p11*wx)*wy-128)/128;
      }
    }
  }
  return out;
}

// 复刻修复后的 augmentRaw
function augmentRaw(raw, size, augment, rng) {
  const out = new Float32Array(raw.length);
  const flipH = !!(augment && augment.horizontalFlip && rng() < 0.5);
  let brightness = 1, contrast = 1;
  if (augment) {
    if (augment.brightness > 0) brightness = 1 + (rng()*2-1)*augment.brightness;
    if (augment.contrast && augment.contrast[1] > augment.contrast[0]) contrast = augment.contrast[0] + rng()*(augment.contrast[1]-augment.contrast[0]);
  }
  for (let y=0;y<size;y++) for (let x=0;x<size;x++){
    const tx = flipH ? size-1-x : x;
    const si=(y*size+x)*3, di=(y*size+tx)*3;
    for (let c=0;c<3;c++){
      let v=raw[si+c];
      v=(v-1.0)*contrast+1.0;
      v*=brightness;
      out[di+c]=Math.max(-1,Math.min(1,v));
    }
  }
  return { data: out, flipH };
}

(async()=>{
  const { train } = listSamples(config);
  const d = decodeImage(train[0].filePath);
  const raw = preprocess(d, 416);
  let mn=1e9,mx=-1e9,sum=0; for (const v of raw){ if(v<mn)mn=v; if(v>mx)mx=v; sum+=v; }
  console.log(`loadRaw 范围: min=${mn.toFixed(3)} max=${mx.toFixed(3)} mean=${(sum/raw.length).toFixed(3)}`);
  const rng = mulberry32(1234);
  const aug = augmentRaw(raw, 416, config.augment, rng);
  let amn=1e9,amx=-1e9,asum=0; for (const v of aug.data){ if(v<amn)amn=v; if(v>amx)amx=v; asum+=v; }
  console.log(`augmentRaw 范围: min=${amn.toFixed(3)} max=${amx.toFixed(3)} mean=${(asum/aug.data.length).toFixed(3)}`);
  console.log(`flipH=${aug.flipH}`);
})();
