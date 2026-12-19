// Pure-CQD fit of the parallel set only (one parameter, D_c1 -> k_i), for f = 1 and f = 7.
// Run: node fit_parallel_only.js
const { fit, resid, ssq, ki } = require('./fig12_scaled.js');
for (const f of [1, 7]) for (const dirMode of ['baseline', 5.7571]) {
  const o = { f, dirMode, sets: 'par', rlc: false };
  const r = fit([f === 1 ? 0.06 : 1.0], o), D1 = r.p[0], c0 = r.chi2;
  // profile Delta chi2 = 1 interval by bisection on each side
  const side = s => { let a = D1, b = D1 * (s > 0 ? 3 : 0.2);
    for (let i = 0; i < 60; i++) { const m = (a + b) / 2; (ssq(resid([m], o)) - c0 < 1) ? a = m : b = m; } return (a + b) / 2; };
  const lo = side(-1), hi = side(1);
  console.log(`f=${f}  DIR=${dirMode === 'baseline' ? 'baseline (' + r.m.DIR.toFixed(2) + ')' : dirMode}  D_c1=${D1.toFixed(4)}  k_i=${ki(D1).toExponential(3)}  [${ki(lo).toExponential(2)}, ${ki(hi).toExponential(2)}]  chi2=${c0.toFixed(2)}/8  max|res|=${Math.max(...r.m.par.map((v, i) => Math.abs(v - [0.5,1.32,2.03,2.52,3.02,3.62,4.28,4.78][i]))).toFixed(2)} px`);
}
