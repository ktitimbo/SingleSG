// Alternative fitting strategies: antiparallel-only fits and a joint fit with the SG0 factor f free.
// Run: node fit_alternatives.js
const { resid, ssq, ki } = require('./fig12_scaled.js');
const golden = (fn, a, b, n = 40) => { const r = (Math.sqrt(5) - 1) / 2; let c = b - r*(b-a), d = a + r*(b-a), fc = fn(c), fd = fn(d);
  for (let i = 0; i < n; i++) { if (fc < fd) { b = d; d = c; fd = fc; c = b - r*(b-a); fc = fn(c); } else { a = c; c = d; fc = fd; d = a + r*(b-a); fd = fn(d); } }
  return (fc < fd) ? [c, fc] : [d, fd]; };
const D1grid = [0.005, 0.01, 0.02, 0.04, 0.06, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0];

for (const f of [1, 7]) {
  console.log(`\n===== f = ${f} =====`);
  console.log('A) antiparallel only, pure CQD (strict rule), D_c1 free:');
  for (const D1 of [0.005, 0.02, 0.06, 0.2, 0.5, 1.0, 2.0]) {
    const o = { f, dirMode: 'baseline', sets: 'anti', rlc: false };
    console.log(`   D_c1=${D1}  k_i=${ki(D1).toExponential(2)}  chi2=${ssq(resid([D1], o)).toFixed(2)}`);
  }
  console.log('B) antiparallel only, D_c1 and RLC free (RLC minimized at each D_c1):');
  const o = { f, dirMode: 'baseline', sets: 'anti', rlc: true };
  let best = [0, 1e9, 0];
  for (const D1 of D1grid) {
    const [R, c] = golden(R => ssq(resid([D1, R], o)), 0, 30);
    if (c < best[1]) best = [D1, c, R];
    console.log(`   D_c1=${D1}  k_i=${ki(D1).toExponential(2)}  best RLC=${R.toFixed(3)}  chi2=${c.toFixed(3)}  w_ret(3.6A)=${(1-Math.exp(-R*D1*3.6/(1.03869*f))).toFixed(3)}`);
  }
}

console.log('\n===== C) both sets, SG0 factor f free as well (D_c1, RLC, f) =====');
console.log('profile over f (D_c1, RLC re-optimized):');
for (const f of [1, 3, 5, 6, 6.5, 7, 7.5, 8]) {
  const o = { f, dirMode: 'baseline', sets: 'both', rlc: true };
  let best = [0, 1e9, 0];
  for (const D1 of [0.02,0.04,0.06,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.4]) {
    const [R, c] = golden(R => ssq(resid([D1, R], o)), 0, 3, 30);
    if (c < best[1]) best = [D1, c, R];
  }
  console.log(`   f=${f}  best D_c1~${best[0]}  k_i~${ki(best[0]).toExponential(2)}  chi2=${best[1].toFixed(2)}`);
}
