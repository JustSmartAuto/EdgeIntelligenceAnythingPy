/*
 * LocalMesh-TFJS: global similarity localization + local control-grid refinement.
 * Core dense sampling / NCC / rectification runs as TensorFlow.js tensor ops.
 */
(function (global, factory) {
  const tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  const api = factory(tf);
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.LocalMeshTFJS = api;
})(typeof self !== 'undefined' ? self : (typeof globalThis !== 'undefined' ? globalThis : this), function (tf) {
  'use strict';

  const DEFAULTS = {
    maxDim: 640,
    gridSize: 4,
    maxTargets: 3,
    baseScale: null,
    templateMaxKeypoints: 260,
    sceneMaxKeypoints: 900,
    descriptorRadius: 9.5,
    matchThreshold: 0.45,
    maxMatchesPerKeypoint: 4,
    minInliers: 8,
    ransacTolerance: 5.5,
    nmsMinDistance: 6,
    minScore: 0.45,
    maxDeformation: 16,
    smoothness: 19,
    refinementPasses: 3,
    normalSearchSteps: 33,
    patchRadius: 12,
    patchStep: 3,
    scoreStride: 3,
    computeRectified: false,
    rectifiedIndex: 0
  };

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function toGrayArray(imageTensor) {
    return tf.tidy(() => {
      const x = imageTensor.rank === 2 ? imageTensor : imageTensor.mean(2);
      return x.toFloat().dataSync();
    });
  }

  function toGrayTensor2d(gray, w, h) {
    return tf.tensor2d(gray, [h, w], 'float32');
  }

  function bilinearSample(image3d, xs, ys) {
    return tf.tidy(() => {
      const h = image3d.shape[0], w = image3d.shape[1];
      const flat = image3d.reshape([h * w, image3d.shape[2]]);
      const xc = tf.clipByValue(xs, 0, w - 1.001);
      const yc = tf.clipByValue(ys, 0, h - 1.001);
      const x0 = tf.floor(xc).toInt(), y0 = tf.floor(yc).toInt();
      const x1 = tf.minimum(x0.add(1), w - 1), y1 = tf.minimum(y0.add(1), h - 1);
      const wx = xc.sub(x0).expandDims(1), wy = yc.sub(y0).expandDims(1);
      const i00 = y0.mul(w).add(x0).toInt(), i10 = y0.mul(w).add(x1).toInt();
      const i01 = y1.mul(w).add(x0).toInt(), i11 = y1.mul(w).add(x1).toInt();
      const p00 = tf.gather(flat, i00), p10 = tf.gather(flat, i10);
      const p01 = tf.gather(flat, i01), p11 = tf.gather(flat, i11);
      const top = p00.mul(tf.scalar(1).sub(wx)).add(p10.mul(wx));
      const bot = p01.mul(tf.scalar(1).sub(wx)).add(p11.mul(wx));
      return top.mul(tf.scalar(1).sub(wy)).add(bot.mul(wy));
    });
  }

  function sampleBilinearJS(data, w, h, x, y) {
    if (x < 0 || y < 0 || x > w - 1 || y > h - 1) return null;
    const x0 = Math.floor(x), y0 = Math.floor(y);
    const x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1);
    const fx = x - x0, fy = y - y0;
    const a = data[y0 * w + x0], b = data[y0 * w + x1];
    const c = data[y1 * w + x0], d = data[y1 * w + x1];
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
  }

  function computeGradients(gray, w, h) {
    const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        gx[i] = (gray[i + 1] - gray[i - 1]) * 0.5;
        gy[i] = (gray[i + w] - gray[i - w]) * 0.5;
      }
    }
    return { gx, gy };
  }

  function boxSmooth(src, w, h, r) {
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    const norm = 1 / (2 * r + 1);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let k = -r; k <= r; k++) s += src[y * w + Math.min(w - 1, Math.max(0, x + k))];
        tmp[y * w + x] = s * norm;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let k = -r; k <= r; k++) s += tmp[Math.min(h - 1, Math.max(0, y + k)) * w + x];
        out[y * w + x] = s * norm;
      }
    }
    return out;
  }

  function detectKeypoints(gray, mask, w, h, maxCount, minDist) {
    const { gx, gy } = computeGradients(gray, w, h);
    const ixx = boxSmooth(gx.map ? gx.map(v => v * v) : Float32Array.from(gx, v => v * v), w, h, 2);
    const iyy = boxSmooth(Float32Array.from(gy, v => v * v), w, h, 2);
    const ixy = boxSmooth(Float32Array.from(gx, (v, i) => v * gy[i]), w, h, 2);
    const margin = 16;
    const cand = [];
    for (let y = margin; y < h - margin; y++) {
      for (let x = margin; x < w - margin; x++) {
        const i = y * w + x;
        if (mask && mask[i] < 128) continue;
        const det = ixx[i] * iyy[i] - ixy[i] * ixy[i];
        const tr = ixx[i] + iyy[i];
        const resp = det - 0.04 * tr * tr;
        if (resp <= 0) continue;
        let isMax = true;
        for (let dy = -2; dy <= 2 && isMax; dy++) {
          for (let dx = -2; dx <= 2; dx++) {
            if (dx === 0 && dy === 0) continue;
            const j = (y + dy) * w + (x + dx);
            const d2 = det - 0.04 * (ixx[j] + iyy[j]) * (ixx[j] + iyy[j]);
            if (d2 > resp) { isMax = false; break; }
          }
        }
        if (isMax) cand.push({ x, y, resp });
      }
    }
    cand.sort((a, b) => b.resp - a.resp);
    const kept = [];
    const md2 = minDist * minDist;
    for (const c of cand) {
      let ok = true;
      for (const p of kept) {
        const dx = p.x - c.x, dy = p.y - c.y;
        if (dx * dx + dy * dy < md2) { ok = false; break; }
      }
      if (ok) {
        const ori = dominantOrientation(gx, gy, w, h, c.x, c.y, 11);
        kept.push({ x: c.x, y: c.y, response: c.resp, orientation: ori });
        if (kept.length >= maxCount) break;
      }
    }
    return { keypoints: kept, gx, gy };
  }

  function dominantOrientation(gx, gy, w, h, cx, cy, radius) {
    const bins = new Float32Array(16);
    for (let y = Math.max(1, cy - radius); y <= Math.min(h - 2, cy + radius); y++) {
      for (let x = Math.max(1, cx - radius); x <= Math.min(w - 2, cx + radius); x++) {
        const dx = x - cx, dy = y - cy, d2 = dx * dx + dy * dy;
        if (d2 > radius * radius) continue;
        const i = y * w + x;
        const mag = Math.hypot(gx[i], gy[i]) * Math.exp(-d2 / (2 * 5 * 5));
        let ang = Math.atan2(gy[i], gx[i]);
        if (ang < 0) ang += Math.PI * 2;
        const b = Math.floor(ang / (Math.PI * 2) * 16) % 16;
        bins[b] += mag;
      }
    }
    let s1 = new Float32Array(16);
    for (let p = 0; p < 2; p++) {
      const next = new Float32Array(16);
      for (let b = 0; b < 16; b++) next[b] = (bins[(b + 15) % 16] + 2 * bins[b] + bins[(b + 1) % 16]) * 0.25;
      if (p === 0) s1 = next; else s1 = next;
    }
    let best = 0;
    for (let b = 1; b < 16; b++) if (s1[b] > s1[best]) best = b;
    return ((best + 0.5) / 16) * Math.PI * 2;
  }

  function buildDescriptors(gray, keypoints, w, h, radius, binsSide) {
    const B = binsSide || 12;
    const D = B * B;
    const desc = new Float32Array(keypoints.length * D);
    for (let n = 0; n < keypoints.length; n++) {
      const kp = keypoints[n];
      const co = Math.cos(kp.orientation), si = Math.sin(kp.orientation);
      const vec = new Float32Array(D);
      let sum = 0, sum2 = 0, cnt = 0;
      for (let r = 0; r < B; r++) {
        for (let c = 0; c < B; c++) {
          const lx = (c / (B - 1) * 2 - 1) * radius;
          const ly = (r / (B - 1) * 2 - 1) * radius;
          const v = sampleBilinearJS(gray, w, h, kp.x + co * lx - si * ly, kp.y + si * lx + co * ly) || 0;
          const k = r * B + c;
          vec[k] = v; sum += v; sum2 += v * v; cnt++;
        }
      }
      const mean = sum / cnt;
      const variance = Math.max(1e-6, sum2 / cnt - mean * mean);
      const inv = 1 / Math.sqrt(cnt * variance);
      for (let k = 0; k < D; k++) desc[n * D + k] = (vec[k] - mean) * inv;
    }
    return desc;
  }

  function extractFeatures(gray, mask, w, h, maxKeypoints, radius, minDist) {
    const det = detectKeypoints(gray, mask, w, h, maxKeypoints, minDist || 8);
    const descriptors = buildDescriptors(gray, det.keypoints, w, h, radius || 11, 12);
    return { keypoints: det.keypoints, descriptors, dim: 144, width: w, height: h };
  }

  function findMatches(tFeat, sFeat, threshold, maxPerKeypoint) {
    const tn = tFeat.keypoints.length, sn = sFeat.keypoints.length, D = tFeat.dim;
    const td = tFeat.descriptors, sd = sFeat.descriptors;
    const sims = tf.tidy(() => {
      const a = tf.tensor2d(td, [tn, D]), b = tf.tensor2d(sd, [sn, D]);
      return tf.matMul(a, b, false, true);
    });
    const mat = sims.dataSync();
    sims.dispose();
    const pool = [];
    for (let i = 0; i < tn; i++) {
      const cands = [];
      for (let j = 0; j < sn; j++) {
        const s = mat[i * sn + j];
        if (s >= threshold) cands.push({ ti: i, si: j, sim: s });
      }
      cands.sort((a, b) => b.sim - a.sim);
      for (let k = 0; k < Math.min(maxPerKeypoint, cands.length); k++) pool.push(cands[k]);
    }
    return pool;
  }

  function similarityFromTwo(t1, t2, s1, s2) {
    const dtu = t2.x - t1.x, dtv = t2.y - t1.y;
    const dsx = s2.x - s1.x, dsy = s2.y - s1.y;
    const dtLen = Math.hypot(dtu, dtv);
    const dsLen = Math.hypot(dsx, dsy);
    if (dtLen < 20 || dsLen < 20) return null;
    const scale = dsLen / dtLen;
    if (scale < 0.45 || scale > 2.2) return null;
    const theta = Math.atan2(dsy, dsx) - Math.atan2(dtv, dtu);
    const c = Math.cos(theta) * scale, sn = Math.sin(theta) * scale;
    const a11 = c, a12 = -sn, a21 = sn, a22 = c;
    return { a11, a12, a21, a22, tx: s1.x - (a11 * t1.x + a12 * t1.y), ty: s1.y - (a21 * t1.x + a22 * t1.y), scale, theta };
  }

  function applySim(m, u, v) {
    return [m.a11 * u + m.a12 * v + m.tx, m.a21 * u + m.a22 * v + m.ty];
  }

  function poseFromMatrix(m, tw, th) {
    const [cx, cy] = applySim(m, (tw - 1) / 2, (th - 1) / 2);
    return { cx, cy, theta: Math.atan2(m.a21, m.a11), scale: Math.hypot(m.a11, m.a21) };
  }

  function matrixFromPose(pose, tw, th) {
    const c = Math.cos(pose.theta) * pose.scale, s = Math.sin(pose.theta) * pose.scale;
    const u0 = (tw - 1) / 2, v0 = (th - 1) / 2;
    return {
      a11: c, a12: -s, a21: s, a22: c,
      tx: pose.cx - (c * u0 - s * v0),
      ty: pose.cy - (s * u0 + c * v0),
      theta: pose.theta, scale: pose.scale
    };
  }

  function fitSimilarityLeastSquares(pairs, tKps, sKps) {
    const n = pairs.length;
    if (n < 2) return null;
    let mtu = 0, mtv = 0, msx = 0, msy = 0;
    for (const p of pairs) { const t = tKps[p.ti], s = sKps[p.si]; mtu += t.x; mtv += t.y; msx += s.x; msy += s.y; }
    mtu /= n; mtv /= n; msx /= n; msy /= n;
    let aa = 0, bb = 0, norm = 0;
    for (const p of pairs) {
      const t = tKps[p.ti], s = sKps[p.si];
      const du = t.x - mtu, dv = t.y - mtv, dx = s.x - msx, dy = s.y - msy;
      aa += du * dx + dv * dy; bb += du * dy - dv * dx;
      norm += du * du + dv * dv;
    }
    if (norm < 1e-6) return null;
    const a11 = aa / norm, a21 = bb / norm, a12 = -a21, a22 = a11;
    return { a11, a12, a21, a22, tx: msx - (a11 * mtu + a12 * mtv), ty: msy - (a21 * mtu + a22 * mtv), scale: Math.hypot(a11, a21), theta: Math.atan2(a21, a11) };
  }

  function localizeInstances(tFeat, sFeat, tw, th, opts) {
    const pool = findMatches(tFeat, sFeat, opts.matchThreshold, opts.maxMatchesPerKeypoint);
    const byTi = Array.from({ length: tFeat.keypoints.length }, () => []);
    for (const m of pool) byTi[m.ti].push(m);
    const tKps = tFeat.keypoints, sKps = sFeat.keypoints;
    const blockedScene = new Uint8Array(sKps.length);
    const results = [];
    const tol2 = opts.ransacTolerance * opts.ransacTolerance;

    for (let inst = 0; inst < (opts.maxTargets || 3); inst++) {
      const activeTis = [];
      for (let i = 0; i < tKps.length; i++) if (byTi[i].length) activeTis.push(i);
      if (activeTis.length < 3) break;

      const seedTis = [];
      for (const ti of activeTis) {
        if (seedTis.every(s => Math.hypot(tKps[s].x - tKps[ti].x, tKps[s].y - tKps[ti].y) >= tw * 0.13)) seedTis.push(ti);
        if (seedTis.length >= 32) break;
      }
      const candLists = activeTis.map(ti => byTi[ti].filter(c => !blockedScene[c.si]).map(c => c.si));
      const flatCand = new Int32Array(candLists.reduce((acc, l) => acc + l.length, 0));
      const offsets = new Int32Array(candLists.length + 1);
      let pos = 0;
      candLists.forEach((l, i) => { offsets[i] = pos; for (const v of l) flatCand[pos++] = v; });
      offsets[candLists.length] = pos;
      const sxArr = new Float32Array(sKps.length), syArr = new Float32Array(sKps.length);
      for (let i = 0; i < sKps.length; i++) { sxArr[i] = sKps[i].x; syArr[i] = sKps[i].y; }
      const nAct = activeTis.length;

      const scoreMatrix = (m) => {
        const pairs = [];
        for (let k = 0; k < nAct; k++) {
          const t = tKps[activeTis[k]];
          const px = m.a11 * t.x + m.a12 * t.y + m.tx, py = m.a21 * t.x + m.a22 * t.y + m.ty;
          let bestSi = -1, bestD2 = tol2;
          for (let j = offsets[k]; j < offsets[k + 1]; j++) {
            const si = flatCand[j];
            const dx = sxArr[si] - px, dy = syArr[si] - py, d2 = dx * dx + dy * dy;
            if (d2 < bestD2) { bestD2 = d2; bestSi = si; }
          }
          if (bestSi >= 0) pairs.push({ ti: activeTis[k], si: bestSi });
        }
        return pairs;
      };

      let bestPairs = [];
      let bestMat = null;
      const stride = Math.max(1, Math.floor(seedTis.length * (seedTis.length - 1) * 8 / 6000));
      let hypIdx = 0;
      for (let a = 0; a < seedTis.length; a++) {
        for (let b = a + 1; b < seedTis.length; b++) {
          const ti1 = seedTis[a], ti2 = seedTis[b];
          if (Math.hypot(tKps[ti1].x - tKps[ti2].x, tKps[ti1].y - tKps[ti2].y) < 24) continue;
          for (const m1 of byTi[ti1]) {
            if (blockedScene[m1.si]) continue;
            for (const m2 of byTi[ti2]) {
              if (m2.si === m1.si || blockedScene[m2.si]) continue;
              hypIdx++;
              if (hypIdx % stride !== 0) continue;
              const m = similarityFromTwo(tKps[ti1], tKps[ti2], sKps[m1.si], sKps[m2.si]);
              if (!m || m.scale < 0.75 || m.scale > 1.35) continue;
              const pairs = scoreMatrix(m);
              if (pairs.length > bestPairs.length) { bestPairs = pairs; bestMat = m; }
            }
          }
        }
      }
      if (!bestMat || bestPairs.length < opts.minInliers) break;

      let matrix = bestMat, inliers = bestPairs;
      for (let ref = 0; ref < 3; ref++) {
        const fitted = fitSimilarityLeastSquares(inliers, tKps, sKps);
        if (!fitted) break;
        matrix = fitted;
        inliers = scoreMatrix(matrix);
      }
      if (inliers.length < opts.minInliers) break;
      const pose = poseFromMatrix(matrix, tw, th);
      pose.inliers = inliers.length;
      results.push(pose);

      const c = Math.cos(matrix.theta), s = Math.sin(matrix.theta);
      const halfU = tw * 0.46, halfV = th * 0.46;
      for (let si = 0; si < sKps.length; si++) {
        const dx = sKps[si].x - pose.cx, dy = sKps[si].y - pose.cy;
        const lu = (c * dx + s * dy) / matrix.scale, lv = (-s * dx + c * dy) / matrix.scale;
        if (Math.abs(lu) < halfU && Math.abs(lv) < halfV) blockedScene[si] = 1;
      }
    }
    return results;
  }

  function makeGraySampler(gray, mask, tw, th, stride) {
    const pts = [];
    const tvals = [];
    let sw = 0, st = 0;
    for (let v = 1; v < th - 1; v += stride) {
      for (let u = 1; u < tw - 1; u += stride) {
        const x = Math.round(u), y = Math.round(v);
        const m = mask ? mask[y * tw + x] / 255 : 1;
        if (m < 0.5) continue;
        pts.push(u, v);
        tvals.push(gray[y * tw + x]);
        sw += m; st += m * gray[y * tw + x];
      }
    }
    const n = tvals.length;
    const meanT = st / Math.max(sw, 1);
    let varT = 0;
    const tc = new Float32Array(n);
    for (let i = 0; i < n; i++) { tc[i] = tvals[i] - meanT; varT += tc[i] * tc[i]; }
    const normT = Math.sqrt(Math.max(varT, 1e-6));
    const uArr = new Float32Array(n), vArr = new Float32Array(n);
    for (let i = 0; i < n; i++) { uArr[i] = pts[i * 2]; vArr[i] = pts[i * 2 + 1]; }
    return { n, u: uArr, v: vArr, tc, normT };
  }

  function scoreMapping(sceneGrayJS, sw, sh, sampler, mapFn) {
    const n = sampler.n;
    const iv = new Float32Array(n);
    let si = 0;
    for (let i = 0; i < n; i++) {
      const [x, y] = mapFn(sampler.u[i], sampler.v[i]);
      const val = sampleBilinearJS(sceneGrayJS, sw, sh, x, y);
      iv[i] = val === null ? 0 : val;
      si += iv[i];
    }
    const meanI = si / Math.max(n, 1);
    let cov = 0, varI = 0;
    for (let i = 0; i < n; i++) { const d = iv[i] - meanI; cov += sampler.tc[i] * d; varI += d * d; }
    return cov / (Math.sqrt(varI) * sampler.normT + 1e-6);
  }

  function refineAffinePose(sceneGrayJS, sw, sh, pose, sampler, tw, th, opts) {
    let p = { cx: pose.cx, cy: pose.cy, theta: pose.theta, scale: pose.scale, inliers: pose.inliers || 0 };
    const evalPose = (q) => {
      const c = Math.cos(q.theta) * q.scale, sn = Math.sin(q.theta) * q.scale;
      const a12 = -sn, a22 = c;
      const n = sampler.n, iv = new Float32Array(n);
      let si = 0;
      for (let i = 0; i < n; i++) {
        const du = sampler.u[i] - (tw - 1) / 2, dv = sampler.v[i] - (th - 1) / 2;
        const x = q.cx + c * du + a12 * dv, y = q.cy + sn * du + a22 * dv;
        const val = sampleBilinearJS(sceneGrayJS, sw, sh, x, y);
        iv[i] = val === null ? 0 : val; si += iv[i];
      }
      const meanI = si / n;
      let cov = 0, varI = 0;
      for (let i = 0; i < n; i++) { const d = iv[i] - meanI; cov += sampler.tc[i] * d; varI += d * d; }
      return cov / (Math.sqrt(varI) * sampler.normT + 1e-6);
    };
    let bestScore = evalPose(p);
    const consider = (q) => {
      const sc = evalPose(q);
      if (sc > bestScore) { bestScore = sc; p = Object.assign({}, q, { inliers: p.inliers }); }
    };

    const snap = { cx: p.cx, cy: p.cy, theta: p.theta, scale: p.scale };
    const tr = opts.transRadius || 24, tstep = Math.max(2, Math.round(tr / 3));
    for (let dy = -tr; dy <= tr + 1e-6; dy += tstep) {
      for (let dx = -tr; dx <= tr + 1e-6; dx += tstep) consider({ cx: snap.cx + dx, cy: snap.cy + dy, theta: snap.theta, scale: snap.scale });
    }
    const afterTrans = { cx: p.cx, cy: p.cy };
    for (let da = -0.16; da <= 0.161; da += 0.04) consider({ cx: afterTrans.cx, cy: afterTrans.cy, theta: snap.theta + da, scale: snap.scale });

    const schedule = [
      { da: 0.03, ds: 0.05, dt: 4.0 },
      { da: 0.012, ds: 0.02, dt: 1.5 },
      { da: 0.005, ds: 0.008, dt: 0.5 }
    ];
    for (const step of schedule) {
      for (let pass = 0; pass < 2; pass++) {
        const cand = [];
        for (const da of [-step.da, 0, step.da]) {
          for (const ds of [-step.ds, 0, step.ds]) cand.push({ cx: p.cx, cy: p.cy, theta: p.theta + da, scale: p.scale * (1 + ds) });
        }
        for (const dt of [-step.dt, 0, step.dt]) {
          cand.push({ cx: p.cx + dt, cy: p.cy, theta: p.theta, scale: p.scale });
          cand.push({ cx: p.cx, cy: p.cy + dt, theta: p.theta, scale: p.scale });
        }
        for (const q of cand) consider(q);
      }
    }
    return { pose: p, score: bestScore };
  }

  function interpBilinearGrid(grid, i, j, ni, nj) {
    const i0 = Math.min(ni - 1, Math.max(0, Math.floor(i))), i1 = Math.min(ni - 1, i0 + 1);
    const j0 = Math.min(nj - 1, Math.max(0, Math.floor(j))), j1 = Math.min(nj - 1, j0 + 1);
    const fi = Math.min(1, Math.max(0, i - i0)), fj = Math.min(1, Math.max(0, j - j0));
    return (grid[i0][j0] * (1 - fi) + grid[i0][j1] * fi) * (1 - fj) +
           (grid[i1][j0] * (1 - fi) + grid[i1][j1] * fi) * fj;
  }

  function smoothDisplacementField(dvx, dvy, conf, G, smoothness, maxDeformation) {
    const baseLam = Math.min(2.5, Math.max(0.05, smoothness / 16));
    let x = Float32Array.from(dvx), y = Float32Array.from(dvy);
    for (let iter = 0; iter < 12; iter++) {
      const nx = new Float32Array(x), ny = new Float32Array(y);
      for (let i = 0; i < G; i++) {
        for (let j = 0; j < G; j++) {
          const k = i * G + j;
          let wx = 0, wy = 0, wsum = 0;
          const addN = (idx) => { const w = 0.15 + conf[idx]; wx += w * x[idx]; wy += w * y[idx]; wsum += w; };
          if (i > 0) addN(k - G);
          if (i < G - 1) addN(k + G);
          if (j > 0) addN(k - 1);
          if (j < G - 1) addN(k + 1);
          const nbX = wx / Math.max(wsum, 1e-6), nbY = wy / Math.max(wsum, 1e-6);
          const dataW = conf[k];
          const total = dataW + baseLam;
          nx[k] = (dataW * dvx[k] + baseLam * nbX) / total;
          ny[k] = (dataW * dvy[k] + baseLam * nbY) / total;
        }
      }
      x = nx; y = ny;
    }
    for (let k = 0; k < x.length; k++) {
      const len = Math.hypot(x[k], y[k]);
      if (len > maxDeformation) { x[k] *= maxDeformation / len; y[k] *= maxDeformation / len; }
    }
    return { x, y };
  }

  function localMeshRefine(sceneGrayJS, sw, sh, tGray, tMask, tw, th, pose, opts) {
    const G = opts.gridSize, nNodes = G * G;
    const baseU = [], baseV = [];
    for (let i = 0; i < G; i++) {
      for (let j = 0; j < G; j++) { baseU.push(j / (G - 1) * (tw - 1)); baseV.push(i / (G - 1) * (th - 1)); }
    }
    const m0 = matrixFromPose(pose, tw, th);
    const cosT = Math.cos(pose.theta), sinT = Math.sin(pose.theta), sPose = pose.scale;
    const grads = computeGradients(tGray, tw, th);

    const patchOffsets = [];
    for (let dv = -opts.patchRadius; dv <= opts.patchRadius + 1e-6; dv += opts.patchStep) {
      for (let du = -opts.patchRadius; du <= opts.patchRadius + 1e-6; du += opts.patchStep) patchOffsets.push([du, dv]);
    }
    const K = patchOffsets.length;
    const pox = new Float32Array(nNodes * K), poy = new Float32Array(nNodes * K);
    const weights = new Float32Array(nNodes * K);
    const tCentered = new Float32Array(nNodes * K);
    const varT = new Float32Array(nNodes);
    const wSum = new Float32Array(nNodes);

    for (let n = 0; n < nNodes; n++) {
      const u = baseU[n], v = baseV[n];
      let swt = 0, st = 0;
      const rawT = new Float32Array(K);
      for (let k = 0; k < K; k++) {
        const du = patchOffsets[k][0], dv = patchOffsets[k][1];
        pox[n * K + k] = sPose * (cosT * du - sinT * dv);
        poy[n * K + k] = sPose * (sinT * du + cosT * dv);
        const mv = tMask ? sampleBilinearJS(tMask, tw, th, u + du, v + dv) / 255 : 1;
        const w = Math.max(0, Math.min(1, mv || 0));
        weights[n * K + k] = w;
        const tv = sampleBilinearJS(tGray, tw, th, u + du, v + dv) || 0;
        rawT[k] = tv; swt += w; st += w * tv;
      }
      const mean = st / Math.max(swt, 1e-6);
      wSum[n] = Math.max(swt, 1e-6);
      let vt = 0;
      for (let k = 0; k < K; k++) { const c = rawT[k] - mean; tCentered[n * K + k] = c; vt += weights[n * K + k] * c * c; }
      varT[n] = vt;
    }

    const normals = new Float32Array(nNodes * 2);
    for (let n = 0; n < nNodes; n++) {
      const gxv = sampleBilinearJS(grads.gx, tw, th, baseU[n], baseV[n]) || 0;
      const gyv = sampleBilinearJS(grads.gy, tw, th, baseU[n], baseV[n]) || 0;
      let nx = gxv, ny = gyv;
      if (Math.hypot(nx, ny) < 4) { nx = 1; ny = 0; }
      const sx = sPose * (cosT * nx - sinT * ny), sy = sPose * (sinT * nx + cosT * ny);
      const l = Math.hypot(sx, sy) || 1;
      normals[n * 2] = sx / l; normals[n * 2 + 1] = sy / l;
    }
    const baseBX = new Float32Array(nNodes), baseBY = new Float32Array(nNodes);
    for (let n = 0; n < nNodes; n++) {
      baseBX[n] = m0.a11 * baseU[n] + m0.a12 * baseV[n] + m0.tx;
      baseBY[n] = m0.a21 * baseU[n] + m0.a22 * baseV[n] + m0.ty;
    }

    let curDX = new Float32Array(nNodes), curDY = new Float32Array(nNodes);
    const searchRadii = [opts.maxDeformation, opts.maxDeformation * 0.45, Math.max(2, opts.maxDeformation * 0.2)];
    const nodeScores = new Float32Array(nNodes), nodeConf = new Float32Array(nNodes).fill(0.5);
    let finalVX = new Float32Array(nNodes), finalVY = new Float32Array(nNodes);
    const priorW = (opts.priorStrength || 0.5) / (opts.maxDeformation * opts.maxDeformation);
    const candI = new Float32Array(K);

    const search1D = (n, ax, ay, radius, O) => {
      const patchBase = n * K;
      const centerX = baseBX[n] + curDX[n], centerY = baseBY[n] + curDY[n];
      const scores = new Float32Array(O), rawScores = new Float32Array(O);
      let bestObj = -2, bestO = O >> 1;
      for (let o = 0; o < O; o++) {
        const delta = -radius + (2 * radius * o) / (O - 1);
        const bx = centerX + ax * delta, by = centerY + ay * delta;
        let si = 0;
        for (let k = 0; k < K; k++) {
          const v = sampleBilinearJS(sceneGrayJS, sw, sh, bx + pox[patchBase + k], by + poy[patchBase + k]);
          candI[k] = v === null ? 0 : v;
          si += weights[patchBase + k] * candI[k];
        }
        const meanI = si / wSum[n];
        let cov = 0, varI = 0;
        for (let k = 0; k < K; k++) {
          const w = weights[patchBase + k];
          const iv = candI[k] - meanI;
          cov += w * tCentered[patchBase + k] * iv;
          varI += w * iv * iv;
        }
        const sc = cov / (Math.sqrt(varI * varT[n]) + 1e-4);
        const obj = sc - priorW * delta * delta;
        scores[o] = obj; rawScores[o] = sc;
        if (obj > bestObj) { bestObj = obj; bestO = o; }
      }
      const stepOff = 2 * radius / (O - 1);
      let sub = 0;
      if (bestO > 0 && bestO < O - 1) {
        const y0 = scores[bestO - 1], y1 = scores[bestO], y2 = scores[bestO + 1];
        const den = y0 - 2 * y1 + y2;
        if (Math.abs(den) > 1e-6) sub = Math.max(-1, Math.min(1, 0.5 * (y0 - y2) / den));
      }
      return { delta: (bestO - (O - 1) / 2) * stepOff + sub * stepOff, score: rawScores[bestO] };
    };

    for (let pass = 0; pass < opts.refinementPasses; pass++) {
      const radius = Math.min(opts.maxDeformation, searchRadii[Math.min(pass, searchRadii.length - 1)]);
      const O = pass === 0 ? opts.normalSearchSteps : 21;
      for (let n = 0; n < nNodes; n++) {
        const nx = normals[n * 2], ny = normals[n * 2 + 1];
        const tx = -ny, ty = nx;
        const rn = search1D(n, nx, ny, radius, O);
        curDX[n] += rn.delta * nx; curDY[n] += rn.delta * ny;
        const rt = search1D(n, tx, ty, radius * 0.6, Math.max(15, O - 10));
        curDX[n] += rt.delta * tx; curDY[n] += rt.delta * ty;
        const l = Math.hypot(curDX[n], curDY[n]);
        if (l > opts.maxDeformation) { curDX[n] *= opts.maxDeformation / l; curDY[n] *= opts.maxDeformation / l; }
        nodeScores[n] = rt.score;
        const fgFrac = wSum[n] / (K * 0.75);
        nodeConf[n] = Math.max(0.05, Math.min(1, (rt.score - 0.3) / 0.5)) * Math.max(0.15, Math.min(1, fgFrac));
      }
      const sm = smoothDisplacementField(curDX, curDY, nodeConf, G, opts.smoothness, opts.maxDeformation);
      finalVX = sm.x; finalVY = sm.y;
      curDX = Float32Array.from(finalVX); curDY = Float32Array.from(finalVY);
    }
    return buildMeshResult(m0, finalVX, finalVY, baseU, baseV, nodeScores, G, tw, th, tGray, tMask, sceneGrayJS, sw, sh, pose, opts);
  }

  function buildMeshResult(m0, dvx, dvy, baseU, baseV, nodeScores, G, tw, th, tGray, tMask, sceneGrayJS, sw, sh, pose, opts) {
    const sampler = makeGraySampler(tGray, tMask, tw, th, opts.scoreStride);
    const affineMapper = (u, v) => [m0.a11 * u + m0.a12 * v + m0.tx, m0.a21 * u + m0.a22 * v + m0.ty];
    const affineScore = scoreMapping(sceneGrayJS, sw, sh, sampler, affineMapper);

    const makeMapper = (alpha) => {
      const gx = [], gy = [];
      for (let i = 0; i < G; i++) {
        gx.push(Array.from(dvx.slice(i * G, (i + 1) * G), v => v * alpha));
        gy.push(Array.from(dvy.slice(i * G, (i + 1) * G), v => v * alpha));
      }
      return (u, v) => {
        const gi = v / (th - 1) * (G - 1), gj = u / (tw - 1) * (G - 1);
        return [m0.a11 * u + m0.a12 * v + m0.tx + interpBilinearGrid(gx, gi, gj, G, G), m0.a21 * u + m0.a22 * v + m0.ty + interpBilinearGrid(gy, gi, gj, G, G)];
      };
    };
    let bestAlpha = 1, bestMap = makeMapper(1), bestScore = scoreMapping(sceneGrayJS, sw, sh, sampler, bestMap);
    for (const a of [0.85, 0.65, 0.5, 0.3, 0.15, 0]) {
      const mp = makeMapper(a), sc = scoreMapping(sceneGrayJS, sw, sh, sampler, mp);
      if (sc > bestScore) { bestScore = sc; bestAlpha = a; bestMap = mp; }
    }
    const mapFn = bestMap;
    const sampleLine = (fixed, isRow) => {
      const pts = [];
      for (let k = 0; k <= 24; k++) {
        const t = k / 24 * (isRow ? tw - 1 : th - 1);
        pts.push(mapFn(isRow ? t : fixed, isRow ? fixed : t));
      }
      return pts;
    };
    const gridLines = [];
    for (let i = 0; i < G; i++) gridLines.push(sampleLine(i / (G - 1) * (th - 1), true));
    for (let j = 0; j < G; j++) gridLines.push(sampleLine(j / (G - 1) * (tw - 1), false));
    const corners = [[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]].map(p => mapFn(p[0], p[1]));
    const center = mapFn((tw - 1) / 2, (th - 1) / 2);

    const nodes = [];
    const gxGrid = [], gyGrid = [];
    for (let i = 0; i < G; i++) {
      const rowN = [], rx = [], ry = [];
      for (let j = 0; j < G; j++) {
        const n = i * G + j;
        const u = baseU[n], v = baseV[n];
        const bx = m0.a11 * u + m0.a12 * v + m0.tx, by = m0.a21 * u + m0.a22 * v + m0.ty;
        const p = mapFn(u, v);
        rowN.push({ x: p[0], y: p[1], baseX: bx, baseY: by, score: nodeScores[n] });
        rx.push(p[0] - bx); ry.push(p[1] - by);
      }
      nodes.push(rowN); gxGrid.push(rx); gyGrid.push(ry);
    }
    let maxDisp = 0, sumDisp = 0;
    for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) { const l = Math.hypot(gxGrid[i][j], gyGrid[i][j]); maxDisp = Math.max(maxDisp, l); sumDisp += l; }

    return {
      pose, cx: center[0], cy: center[1], theta: pose.theta, scale: pose.scale,
      score: bestScore, affineScore, nccGain: bestScore - affineScore, meshBlend: bestAlpha,
      meanNodeDisplacement: sumDisp / (G * G), maxNodeDisplacement: maxDisp, rawMaxDisplacement: Math.max(...dvx.map((v,i)=>Math.hypot(v,dvy[i]))),
      nodes, gridLines, corners, inliers: pose.inliers || 0, nodeScores: Array.from(nodeScores), mapPoint: mapFn
    };
  }

  function preprocessTemplate(templateRgb, templateMask, sceneW, sceneH, naturalSceneW, naturalSceneH, opts) {
    const [th0, tw0] = templateRgb.shape;
    const baseScale = opts.baseScale || (sceneW / naturalSceneW || 0.25);
    const tw = Math.max(24, Math.round(tw0 * baseScale));
    const th = Math.max(24, Math.round(th0 * baseScale));
    const tRgb = tf.tidy(() => templateRgb.resizeBilinear([th, tw]).toFloat());
    const tMaskT = templateMask ? tf.tidy(() => {
      const m = (templateMask.rank === 2 ? templateMask.expandDims(-1) : templateMask).resizeBilinear([th, tw]).squeeze([-1]);
      return m.max().dataSync()[0] <= 1.01 ? m.mul(255) : m;
    }) : null;
    const tGray = tf.tidy(() => tRgb.mean(2).dataSync());
    const tMask = tMaskT ? tMaskT.dataSync() : null;
    tRgb.dispose(); if (tMaskT) tMaskT.dispose();
    return { gray: tGray, mask: tMask, width: tw, height: th, baseScale };
  }

  async function matchLocalMesh(sceneRgbTensor, templateRgbTensor, templateMaskTensor, options) {
    const opts = Object.assign({}, DEFAULTS, options || {});
    if (sceneRgbTensor.rank !== 3 || sceneRgbTensor.shape[2] !== 3) throw new Error('sceneRgbTensor must be [H,W,3]');
    const tStart = Date.now();
    const [natH, natW] = sceneRgbTensor.shape;
    const naturalW = opts.naturalWidth || natW;
    const sceneW = opts.width || Math.round(natW * (opts.maxDim / Math.max(natW, natH)));
    const sceneH = opts.height || Math.round(natH * (sceneW / natW));
    const tPrep = preprocessTemplate(templateRgbTensor, templateMaskTensor, sceneW, sceneH, naturalW, natH, opts);
    const tFeat = extractFeatures(tPrep.gray, tPrep.mask, tPrep.width, tPrep.height, opts.templateMaxKeypoints, opts.descriptorRadius, opts.nmsMinDistance);

    const t0 = tStart;
    const sceneSmall = tf.tidy(() => sceneRgbTensor.resizeBilinear([sceneH, sceneW]).toFloat());
    const sceneGrayTensor = sceneSmall.mean(2);
    const sceneGrayJS = sceneGrayTensor.dataSync();
    const sFeat = extractFeatures(sceneGrayJS, null, sceneW, sceneH, opts.sceneMaxKeypoints, opts.descriptorRadius, opts.nmsMinDistance);

    const t1 = Date.now();
    let poses = localizeInstances(tFeat, sFeat, tPrep.width, tPrep.height, opts);
    const sampler = makeGraySampler(tPrep.gray, tPrep.mask, tPrep.width, tPrep.height, opts.scoreStride);
    const refined = [];
    for (const p of poses) {
      refined.push(refineAffinePose(sceneGrayJS, sceneW, sceneH, p, sampler, tPrep.width, tPrep.height, opts));
    }
    refined.sort((a, b) => b.score - a.score);
    const filtered = [];
    for (const r of refined) {
      if (r.score < opts.minScore) continue;
      if (filtered.some(q => Math.hypot(q.pose.cx - r.pose.cx, q.pose.cy - r.pose.cy) < tPrep.width * 0.55)) continue;
      filtered.push(r);
      if (opts.maxTargets && filtered.length >= opts.maxTargets) break;
    }
    const t2 = Date.now();
    const matches = [];
    for (const item of filtered) {
      const r = localMeshRefine(sceneGrayJS, sceneW, sceneH, tPrep.gray, tPrep.mask, tPrep.width, tPrep.height, item.pose, opts);
      if (r) {
        r.coarseScore = item.score;
        r.workingSize = [sceneW, sceneH];
        r.templateSize = [tPrep.width, tPrep.height];
    r.workingSize = [sceneW, sceneH];
        matches.push(r);
      }
      if (opts.onProgress) await opts.onProgress(matches.length, filtered.length);
    }
    const t3 = Date.now();
    sceneSmall.dispose(); sceneGrayTensor.dispose();

    const invScale = naturalW / sceneW;
    const toNatural = (x, y) => [x * invScale, y * invScale];
    for (const m of matches) {
      m.centerNatural = toNatural(m.cx, m.cy);
      m.cornersNatural = m.corners.map(p => toNatural(p[0], p[1]));
      m.gridLinesNatural = m.gridLines.map(line => line.map(p => toNatural(p[0], p[1])));
      m.nodesNatural = m.nodes.map(row => row.map(n => ({ x: n.x * invScale, y: n.y * invScale, baseX: n.baseX * invScale, baseY: n.baseY * invScale, score: n.score })));
      m.thetaDeg = m.theta * 180 / Math.PI;
    }

    return {
      matches,
      timings: { featuresMs: t1 - t0, coarseMs: t2 - t1, localMeshMs: t3 - t2, totalMs: t3 - t0 },
      workingSize: [sceneW, sceneH],
      templateWorkingSize: [tPrep.width, tPrep.height],
      baseScale: tPrep.baseScale,
      counts: { templateKeypoints: tFeat.keypoints.length, sceneKeypoints: sFeat.keypoints.length, candidates: poses.length }
    };
  }

  function syntheticWrinkleField(w, h, opts) {
    const options = Object.assign({ amplitude: 14, wavelength: 110, frequencyX: 1.0, seed: 7 }, opts || {});
    const rng = mulberry32(options.seed);
    const phase1 = rng() * 6.28, phase2 = rng() * 6.28;
    const dx = new Float32Array(w * h), dy = new Float32Array(w * h);
    const cx = w * 0.5, cy = h * 0.5, sigma = Math.max(w, h) * 0.42;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const env = Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma * sigma));
        const i = y * w + x;
        dx[i] = options.amplitude * env * Math.sin(2 * Math.PI * y / options.wavelength * options.frequencyX + phase1);
        dy[i] = options.amplitude * 0.65 * env * Math.sin(2 * Math.PI * x / (options.wavelength * 1.15) + phase2);
      }
    }
    return { dx, dy };
  }

  function applySyntheticWrinkle(sceneRgbTensor, opts) {
    const [h, w] = sceneRgbTensor.shape;
    const field = syntheticWrinkleField(w, h, opts);
    const xs = new Float32Array(w * h), ys = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; xs[i] = x + field.dx[i]; ys[i] = y + field.dy[i]; }
    return tf.tidy(() => bilinearSample(sceneRgbTensor, tf.tensor1d(xs), tf.tensor1d(ys)).reshape([h, w, 3]));
  }
  function renderRectified(sceneRgbTensor, match, tw, th) {
    const w = tw || Math.round(match.templateSize ? match.templateSize[0] : 349);
    const h = th || Math.round(match.templateSize ? match.templateSize[1] : 609);
    const xs = new Float32Array(w * h), ys = new Float32Array(w * h);
    for (let v = 0; v < h; v++) {
      for (let u = 0; u < w; u++) { const p = match.mapPoint(u, v), i = v * w + u; xs[i] = p[0]; ys[i] = p[1]; }
    }
    return tf.tidy(() => {
      const img = (match.workingSize && sceneRgbTensor.shape[1] !== match.workingSize[0]) ? sceneRgbTensor.resizeBilinear([match.workingSize[1], match.workingSize[0]]) : sceneRgbTensor;
      return bilinearSample(img, tf.tensor1d(xs), tf.tensor1d(ys)).reshape([h, w, 3]);
    });
  }

  async function refineFromPose(sceneRgbTensor, templateRgbTensor, templateMaskTensor, initialPose, options) {
    const opts = Object.assign({}, DEFAULTS, { transRadius: 10 }, options || {});
    const [natH, natW] = sceneRgbTensor.shape;
    const sceneW = opts.width || Math.round(natW * (opts.maxDim / Math.max(natW, natH)));
    const sceneH = opts.height || Math.round(natH * (sceneW / natW));
    const tPrep = preprocessTemplate(templateRgbTensor, templateMaskTensor, sceneW, sceneH, natW, natH, opts);
    const sceneSmall = tf.tidy(() => sceneRgbTensor.resizeBilinear([sceneH, sceneW]).toFloat());
    const sceneGrayTensor = sceneSmall.mean(2);
    const sceneGrayJS = sceneGrayTensor.dataSync();
    const sampler = makeGraySampler(tPrep.gray, tPrep.mask, tPrep.width, tPrep.height, opts.scoreStride);
    const aff = refineAffinePose(sceneGrayJS, sceneW, sceneH, initialPose, sampler, tPrep.width, tPrep.height, opts);
    const r = localMeshRefine(sceneGrayJS, sceneW, sceneH, tPrep.gray, tPrep.mask, tPrep.width, tPrep.height, aff.pose, opts);
    r.templateSize = [tPrep.width, tPrep.height];
    r.workingSize = [sceneW, sceneH];
    sceneSmall.dispose(); sceneGrayTensor.dispose();
    const invScale = natW / sceneW;
    r.centerNatural = [r.cx * invScale, r.cy * invScale];
    r.thetaDeg = r.theta * 180 / Math.PI;
    r.coarseScore = aff.score;
    return r;
  }

  return {
    DEFAULTS,
    bilinearSample,
    extractFeatures,
    matchLocalMesh,
    refineFromPose,
    renderRectified,
    applySyntheticWrinkle,
    syntheticWrinkleField
  };
});
