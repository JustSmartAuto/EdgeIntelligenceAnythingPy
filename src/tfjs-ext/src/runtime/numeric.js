'use strict';

const tf = require('./tf');

function toArray(value) {
  if (value == null) return value;
  if (Array.isArray(value)) return value;
  if (typeof value.dataSync === 'function') return Array.from(value.dataSync());
  if (typeof value.arraySync === 'function') return value.arraySync();
  return value;
}

/** 两个张量/数组的最大绝对误差。 */
function maxAbsDiff(a, b) {
  const av = toArray(a);
  const bv = toArray(b);
  if (av.length !== bv.length) throw new Error(`shape mismatch: ${av.length} vs ${bv.length}`);
  let max = 0;
  for (let i = 0; i < av.length; i++) max = Math.max(max, Math.abs(av[i] - bv[i]));
  return max;
}

/** 逐元素 allClose，支持相对/绝对容差。 */
function allClose(a, b, { rtol = 1e-5, atol = 1e-6 } = {}) {
  const av = toArray(a);
  const bv = toArray(b);
  if (av.length !== bv.length) return false;
  for (let i = 0; i < av.length; i++) {
    const diff = Math.abs(av[i] - bv[i]);
    if (diff > atol + rtol * Math.abs(bv[i])) return false;
  }
  return true;
}

function assertClose(actual, expected, { rtol = 1e-5, atol = 1e-6, message = '' } = {}) {
  const diff = maxAbsDiff(actual, expected);
  const av = toArray(actual);
  const bv = toArray(expected);
  for (let i = 0; i < bv.length; i++) {
    const limit = atol + rtol * Math.abs(bv[i]);
    if (Math.abs(av[i] - bv[i]) > limit) {
      throw new Error(`${message || 'tensor mismatch'}: index=${i}, diff=${Math.abs(av[i] - bv[i])}, limit=${limit}`);
    }
  }
  return diff;
}

/**
 * 通用数值校验：对每个 case 执行 fn 并与 expected 比较。
 * case = { name, actual, expected, rtol?, atol? }
 */
function validateNumerical(name, fn, cases, options = {}) {
  const results = [];
  for (const testCase of cases) {
    let actual;
    try {
      actual = fn(testCase);
      assertClose(actual, testCase.expected, {
        rtol: testCase.rtol ?? options.rtol,
        atol: testCase.atol ?? options.atol,
        message: `${name}/${testCase.name}`,
      });
      results.push({ name: testCase.name, passed: true });
    } catch (error) {
      results.push({ name: testCase.name, passed: false, error: error.message });
    } finally {
      if (actual && typeof actual.dispose === 'function') actual.dispose();
    }
  }
  return { name, passed: results.every((r) => r.passed), cases: results };
}

module.exports = { tf, toArray, maxAbsDiff, allClose, assertClose, validateNumerical };
