// Strategy "parallel only, then borrow k_i" at f = 7 (f fixed, not fitted).
// Step 1: fit D_c1 (k_i) to the parallel set with pure CQD.
// Step 2: keep D_c1, fit only the retained-label weight to the antiparallel set.
// Writes fit_f7_parallel_then_antiparallel.csv.  Run: node make_csv_parallel_borrow.js
const fs = require('fs');
const { fit, model, ssq, ki, solveDIR, Zpar, Zgeom, Zret, I0, dPar, dAnti, I_REF } = require('./fig12_scaled.js');
const F = 7, SIG = 0.5;
const pf = fit([1.0], { f: F, dirMode: 'baseline', sets: 'par', rlc: false });
const D1 = pf.p[0], DIR = solveDIR(D1), rho = DIR * D1, Z0 = Zpar(0, D1, rho);
const pre = I => { const D0 = D1 * I / (I_REF * F); return { D0, zp: Zpar(D0, D1, rho), zg: Zgeom(D0, D1, rho), zr: Zret(D0, D1, rho) }; };
const P = I0.map(pre);
const anti = (w, q) => 13 * (((1 - w) * q.zg + w * q.zr) / Z0 - 1);
// one-parameter fits of the antiparallel set (closed-form-free 1D golden search)
const golden = (fn, a, b) => { const r = (Math.sqrt(5) - 1) / 2; let c = b - r*(b-a), d = a + r*(b-a);
  for (let i = 0; i < 80; i++) { if (fn(c) < fn(d)) { b = d; d = c; c = b - r*(b-a); } else { a = c; c = d; d = a + r*(b-a); } } return (c + d) / 2; };
const chiLin = k => ssq(P.map((q, i) => (anti(Math.min(1, k * q.D0), q) - dAnti[i]) / SIG));
const chiExp = R => ssq(P.map((q, i) => (anti(1 - Math.exp(-R * q.D0), q) - dAnti[i]) / SIG));
const kappa = golden(chiLin, 0, 2), RLC = golden(chiExp, 0, 2);
console.log(`D_c1 = ${D1.toFixed(4)}  k_i = ${ki(D1).toExponential(3)}  DIR = ${DIR.toFixed(3)}  chi2_par = ${pf.chi2.toFixed(3)}`);
console.log(`kappa = ${kappa.toFixed(4)} (chi2 ${chiLin(kappa).toFixed(3)})   RLC = ${RLC.toFixed(4)} (chi2 ${chiExp(RLC).toFixed(3)})`);
const grid = Array.from({ length: 371 }, (_, i) => +(i * 0.01).toFixed(2));
const rows = [
  'I0_A,dD_parallel_px,dD_antiparallel_px,dD_antiparallel_exp_px,dD_antiparallel_pureCQD_px,Dc0,w_ret'];
for (const I of grid) {
  const q = pre(I), w = Math.min(1, kappa * q.D0);
  const par = 13 * (q.zp / Z0 - 1), a = anti(w, q), ae = anti(1 - Math.exp(-RLC * q.D0), q), as = anti(0, q);
  const fx = v => (Math.abs(v) < 5e-5 ? 0 : v).toFixed(4);
  rows.push([I.toFixed(2), fx(par), fx(a), fx(ae), fx(as),
    q.D0.toFixed(5), w.toFixed(5)].join(','));
}
fs.writeFileSync('fit_f7_parallel_then_antiparallel.csv', rows.join('\n') + '\n');
fs.writeFileSync('fit_f7_parallel_then_antiparallel_params.csv', ['quantity,value,note',
  `f,${F},SG0 field divisor (fixed input; not fitted)`,
  `D_c1,${D1.toFixed(5)},fitted to parallel set only (pure CQD)`,
  `k_i,${ki(D1).toExponential(4)},from D_c1`,
  `DIR,${DIR.toFixed(4)},solved from 13-px baseline`,
  `chi2_parallel,${pf.chi2.toFixed(3)},8 points; sigma 0.5 px`,
  `kappa,${kappa.toFixed(4)},antiparallel linear weight w = kappa*Dc0 (k_i fixed)`,
  `chi2_antiparallel_linear,${chiLin(kappa).toFixed(3)},8 points`,
  `RLC,${RLC.toFixed(4)},antiparallel exponential weight w = 1-exp(-RLC*Dc0) (k_i fixed)`,
  `chi2_antiparallel_exp,${chiExp(RLC).toFixed(3)},8 points`,
  `chi2_antiparallel_pureCQD,${ssq(P.map((q, i) => (anti(0, q) - dAnti[i]) / SIG)).toFixed(1)},w = 0 (strict rule)`].join('\n') + '\n');
// residual table at the data currents
console.log(' I0   par_dig par_fit | anti_dig anti_fit');
P.forEach((q, i) => console.log(`${I0[i].toFixed(2)}  ${(13+dPar[i]).toFixed(2)}  ${(13 + 13*(q.zp/Z0-1)).toFixed(3)} | ${(13+dAnti[i]).toFixed(2)}  ${(13+anti(Math.min(1,kappa*q.D0), q)).toFixed(3)}`));
