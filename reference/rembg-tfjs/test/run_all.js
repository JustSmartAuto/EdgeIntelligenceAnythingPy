/**
 * 测试入口：依次跑单元测试与数值对齐测试。
 * 用法：node test/run_all.js
 */

const unit = require('./unit.test');
const parity = require('./parity.test');

async function main() {
  console.log('=== 单元测试 ===');
  const unitFailed = await unit.main();
  console.log('\n=== 数值对齐测试 ===');
  const parityFailed = await parity.main();
  const total = unitFailed + parityFailed;
  console.log(`\n结果：${total === 0 ? '全部通过' : `${total} 项失败`}`);
  return total;
}

main()
  .then((failed) => process.exit(failed === 0 ? 0 : 1))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
