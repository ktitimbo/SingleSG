// f = 7: fix k_i (i.e. D_c1) from the pure-CQD parallel fit, then fit the antiparallel set only.
// Run: node fit_anti_fixed_ki.js
const fs = require('fs');
const { fit, model, ssq, ki, solveDIR, Zpar, Zgeom, Zret, I0, dAnti, I_REF } = require('./fig12_scaled.js');
const F = 7, SIG = 0.5, DIR_NEW = 5.7571;

// Step 1: parallel-only pure CQD fits (two geometry choices)
const geoms = [
  { name: 'DIR from 13-px baseline', dirMode: 'baseline' },
  { name: 'DIR = 5.7571 (L_d = 0.403 m)', dirMode: DIR_NEW },
];
// retained-label weight forms w(D0; params); all vanish at D0 = 0 so the baseline is kept
const forms = [
  { name: 'exponential  w = 1 - exp(-RLC*D0)', np: 1, p0: [0.3], w: (D0, p) => 1 - Math.exp(-p[0] * D0) },
  { name: 'linear       w = kappa*D0',        np: 1, p0: [0.2], w: (D0, p) => Math.min(1, p[0] * D0) },
  { name: 'saturating   w = wmax*(1-exp(-D0/d))', np: 2, p0: [0.3, 0.5], w: (D0, p) => p[0] * (1 - Math.exp(-D0 / p[1])) },
];

function lm(resid, p) {               // small Levenberg-Marquardt with numeric Jacobian
  let lam = 1e-3;
  const J = q => { const r0 = resid(q); return [r0, q.map((qk, k) => { const h = 1e-6 * Math.max(1e-3, Math.abs(qk)); const s = q.slice(); s[k] += h; return resid(s).map((v, i) => (v - r0[i]) / h); })]; };
  for (let it = 0; it < 200; it++) {
    const [r, Jc] = J(p), n = p.length;
    const A = [...Array(n)].map((_, a) => [...Array(n)].map((_, b) => Jc[a].reduce((s, v, i) => s + v * Jc[b][i], 0)));
    const g = [...Array(n)].map((_, a) => -Jc[a].reduce((s, v, i) => s + v * r[i], 0));
    const M = A.map((row, a) => row.map((v, b) => a === b ? v * (1 + lam) + 1e-12 : v));
    const step = n === 1 ? [g[0] / M[0][0]] : (() => { const d = M[0][0] * M[1][1] - M[0][1] * M[1][0]; return [(M[1][1] * g[0] - M[0][1] * g[1]) / d, (-M[1][0] * g[0] + M[0][0] * g[1]) / d]; })();
    const pn = p.map((v, k) => Math.max(1e-6, v + step[k]));
    if (ssq(resid(pn)) < ssq(r)) { const rel = Math.max(...step.map((s, k) => Math.abs(s / p[k]))); p = pn; lam /= 3; if (rel < 1e-10) break; } else { lam *= 5; if (lam > 1e12) break; }
  }
  const [r, Jc] = J(p), n = p.length;
  const A = [...Array(n)].map((_, a) => [...Array(n)].map((_, b) => Jc[a].reduce((s, v, i) => s + v * Jc[b][i], 0)));
  const err = n === 1 ? [1 / Math.sqrt(A[0][0])] : (() => { const d = A[0][0] * A[1][1] - A[0][1] * A[1][0]; return [Math.sqrt(A[1][1] / d), Math.sqrt(A[0][0] / d)]; })();
  return { p, chi2: ssq(r), err };
}

const csvRows = [['geometry', 'w_form', 'I0_A', 'Dc0', 'w_ret', 'dD_antiparallel_px', 'D_antiparallel_px', 'dD_strict_px']];
for (const g of geoms) {
  const pf = fit([1.0], { f: F, dirMode: g.dirMode, sets: 'par', rlc: false });
  const D1 = pf.p[0];
  const DIR = g.dirMode === 'baseline' ? solveDIR(D1) : g.dirMode, rho = DIR * D1, Z0 = Zpar(0, D1, rho);
  console.log(`\n##### ${g.name}: parallel fit D_c1 = ${D1.toFixed(4)}, k_i = ${ki(D1).toExponential(3)}, chi2_par = ${pf.chi2.toFixed(2)}, DIR = ${DIR.toFixed(3)}`);
  // precompute geometric and retained responses (they do not depend on the w form)
  const pre = I => { const D0 = D1 * I / (I_REF * F); return { D0, zg: Zgeom(D0, D1, rho), zr: Zret(D0, D1, rho) }; };
  const P = I0.map(pre);
  const strict = P.map(q => 13 * (q.zg / Z0 - 1));
  console.log(`strict rule (w = 0): chi2_anti = ${ssq(strict.map((v, i) => (v - dAnti[i]) / SIG)).toFixed(1)}`);
  // pure retained-label limit (w = 1) for reference
  const full = P.map(q => 13 * (q.zr / Z0 - 1));
  console.log(`all labels retained (w = 1): dD from ${full[0].toFixed(2)} to ${full[7].toFixed(2)} px`);
  const grid = Array.from({ length: 371 }, (_, i) => +(i * 0.01).toFixed(2)), PG = grid.map(pre);
  for (const fm of forms) {
    const pred = (p, PP) => PP.map(q => { const w = fm.w(q.D0, p); return 13 * (((1 - w) * q.zg + w * q.zr) / Z0 - 1); });
    const r = lm(p => pred(p, P).map((v, i) => (v - dAnti[i]) / SIG), fm.p0.slice());
    const y = pred(r.p, P);
    const ws = P.map(q => fm.w(q.D0, r.p));
    console.log(`\n  ${fm.name}`);
    console.log(`  params = ${r.p.map((v, k) => `${v.toFixed(4)} +- ${r.err[k].toFixed(4)}`).join(', ')}   chi2_anti = ${r.chi2.toFixed(3)} (8 pts, ${8 - fm.np} dof)   rms = ${Math.sqrt(r.chi2 * SIG * SIG / 8).toFixed(3)} px`);
    console.log('   I0    Dc0    w_ret   dD_dig  dD_fit  resid');
    I0.forEach((I, i) => console.log(`  ${I.toFixed(2)}  ${P[i].D0.toFixed(4)}  ${ws[i].toFixed(4)}  ${dAnti[i].toFixed(2).padStart(6)}  ${y[i].toFixed(3).padStart(6)}  ${(dAnti[i] - y[i]).toFixed(3).padStart(6)}`));
    const yg = pred(r.p, PG);
    PG.forEach((q, i) => csvRows.push([g.dirMode === 'baseline' ? 'DIR_baseline' : 'DIR_5.7571', fm.name.split(' ')[0], grid[i].toFixed(2), q.D0.toFixed(6),
      fm.w(q.D0, r.p).toFixed(6), yg[i].toFixed(5), (13 + yg[i]).toFixed(5), (13 * (q.zg / Z0 - 1)).toFixed(5)]));
  }
}
fs.writeFileSync('fit_antiparallel_f7_fixed_ki.csv', csvRows.map(r => r.join(',')).join('\n') + '\n');
console.log('\nwrote fit_antiparallel_f7_fixed_ki.csv');
