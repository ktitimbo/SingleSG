// Figure 12 analysis repeated with the Revision F SG0 scaling (B0 -> B0/f, f = 7).
// Run: node fig12_scaled.js
const I0 = [0.43, 0.90, 1.40, 1.86, 2.31, 2.75, 3.22, 3.60];
const dPar = [0.50, 1.32, 2.03, 2.52, 3.02, 3.62, 4.28, 4.78];
const dAnti = [0.00, -0.30, -0.55, -0.78, -1.02, -1.36, -1.72, -2.00];
const BASE = 13, I_REF = 1.03869, K_PIX = 6.47, SIG = 0.5, DIR_NEW = 5.7571;
const va = 600.5, ge = 1.76086e11, BL1 = 0.018931 * 0.070;

function gl(n) {
  const x = [], w = [];
  for (let i = 1; i <= n; i++) {
    let z = Math.cos(Math.PI * (i - 0.25) / (n + 0.5)), pp;
    for (let it = 0; it < 100; it++) {
      let p1 = 1, p2 = 0;
      for (let j = 1; j <= n; j++) { const p3 = p2; p2 = p1; p1 = ((2*j-1)*z*p2 - (j-1)*p3) / j; }
      pp = n * (z*p1 - p2) / (z*z - 1);
      const dz = p1 / pp; z -= dz; if (Math.abs(dz) < 1e-15) break;
    }
    x.push(z); w.push(2 / ((1 - z*z) * pp * pp));
  }
  return [x, w];
}
const [GX, GW] = gl(48), [HX, HW] = gl(24);
const integ = (f, a, b, X = GX, W = GW) => { let s = 0; const h = (b-a)/2, m = (b+a)/2;
  for (let i = 0; i < X.length; i++) s += W[i] * f(m + h*X[i]); return s*h; };
const integSplit = (f, pts) => { let s = 0; for (let i = 0; i+1 < pts.length; i++) s += integ(f, pts[i], pts[i+1]); return s; };
const T = (c, q, D) => { const t = Math.tanh(D); return (c + q*t) / (1 + q*c*t); };
function ztil(cin, D1, rho) {
  const C = Math.atanh(Math.max(-1+1e-15, Math.min(1-1e-15, cin)));
  return integ(l => (D1 + rho - l) * Math.tanh(C + l), 0, D1, HX, HW) / (rho*D1 + D1*D1/2);
}
const Zpar = (D0, D1, rho) => 0.5 * integ(c => (1+c) * ztil(T(c, 1, D0), D1, rho), -1, 1);
const Zret = (D0, D1, rho) => 0.5 * integ(c => (1+c) * ztil(-T(c, 1, D0), D1, rho), -1, 1);
function Zgeom(D0, D1, rho) {
  const k = Math.tanh(D0/2);
  return 0.5 * integSplit(c => { const Tp = T(c,1,D0), Tm = T(c,-1,D0);
    const Lp = 1 + Math.min(c, -Tp), Lm = Math.max(0, -Tm - c);
    return Lp*ztil(-Tp, D1, rho) + (Lm > 0 ? Lm*ztil(-Tm, D1, rho) : 0); }, [-1, -k, k, 1]);
}
function solveDIR(D1) {
  const g = DIR => K_PIX*(DIR + 0.5)*Zpar(0, D1, DIR*D1) - BASE;
  let a = 0.01, b = 200; for (let i = 0; i < 80; i++) { const m = (a+b)/2; (g(a)*g(m) <= 0) ? b = m : a = m; }
  return (a+b)/2;
}
// opts: f (SG0 divisor), dirMode ('baseline' | number), sets ('both'|'par'|'anti'), rlc (bool)
function model(p, o) {
  const D1 = p[0], RLC = o.rlc ? p[1] : 0;
  const DIR = o.dirMode === 'baseline' ? solveDIR(D1) : o.dirMode, rho = DIR*D1, Z0 = Zpar(0, D1, rho);
  const r = { DIR, Z0, par: [], anti: [], strict: [], w: [], Dc0: [] };
  for (const I of (o.grid || I0)) {
    const D0 = D1 * I / (I_REF * o.f), w = 1 - Math.exp(-RLC*D0);
    const zg = Zgeom(D0, D1, rho), zr = Zret(D0, D1, rho);
    r.Dc0.push(D0); r.w.push(w);
    r.par.push(BASE*(Zpar(D0, D1, rho)/Z0 - 1));
    r.anti.push(BASE*(((1-w)*zg + w*zr)/Z0 - 1));
    r.strict.push(BASE*(zg/Z0 - 1));
  }
  return r;
}
function resid(p, o) {
  const m = model(p, o), out = [];
  if (o.sets !== 'anti') m.par.forEach((v, i) => out.push((v - dPar[i])/SIG));
  if (o.sets !== 'par') m.anti.forEach((v, i) => out.push((v - dAnti[i])/SIG));
  return out;
}
const ssq = r => r.reduce((s, v) => s + v*v, 0);
function solve(A, g) { // small dense solve, Gaussian elimination
  const n = g.length, M = A.map((row, i) => [...row, g[i]]);
  for (let i = 0; i < n; i++) { for (let j = i+1; j < n; j++) { const f = M[j][i]/M[i][i]; for (let k = i; k <= n; k++) M[j][k] -= f*M[i][k]; } }
  const x = Array(n).fill(0); for (let i = n-1; i >= 0; i--) { let s = M[i][n]; for (let k = i+1; k < n; k++) s -= M[i][k]*x[k]; x[i] = s/M[i][i]; }
  return x;
}
function inv(A) { const n = A.length; return A.map((_, j) => solve(A, A.map((__, i) => i === j ? 1 : 0))).map((col, j, C) => C.map(c => c[j])); }
function jac(p, o) {
  const r0 = resid(p, o), J = r0.map(() => p.map(() => 0));
  p.forEach((pk, k) => { const h = 1e-6*Math.max(1e-2, Math.abs(pk)); const q = p.slice(); q[k] += h;
    resid(q, o).forEach((v, i) => J[i][k] = (v - r0[i])/h); });
  return [r0, J];
}
function fit(p, o) {
  let lam = 1e-3;
  for (let it = 0; it < 60; it++) {
    const [r, J] = jac(p, o), n = p.length;
    const A = [...Array(n)].map(() => Array(n).fill(0)), g = Array(n).fill(0);
    J.forEach((row, i) => { for (let a = 0; a < n; a++) { g[a] -= row[a]*r[i]; for (let b = 0; b < n; b++) A[a][b] += row[a]*row[b]; } });
    const M = A.map((row, a) => row.map((v, b) => a === b ? v*(1+lam) : v));
    const step = solve(M, g), pn = p.map((v, k) => Math.max(1e-6, v + step[k]));
    if (ssq(resid(pn, o)) < ssq(r)) { const rel = Math.max(...step.map((s, k) => Math.abs(s/p[k]))); p = pn; lam /= 3; if (rel < 1e-9) break; } else lam *= 5;
  }
  const [r, J] = jac(p, o), n = p.length;
  const A = [...Array(n)].map(() => Array(n).fill(0));
  J.forEach(row => { for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) A[a][b] += row[a]*row[b]; });
  const cov = inv(A);
  return { p, chi2: ssq(r), err: cov.map((row, i) => Math.sqrt(row[i])), cov, m: model(p, o) };
}
const ki = D1 => D1*va/(ge*BL1);
function report(title, res, o) {
  const { p, err, chi2, m, cov } = res;
  console.log(`\n=== ${title} ===`);
  console.log(`D_c1 = ${p[0].toFixed(4)} +- ${err[0].toFixed(4)}   k_i = ${ki(p[0]).toExponential(3)} +- ${ki(err[0]).toExponential(2)}` +
    (o.rlc ? `   RLC = ${p[1].toFixed(3)} +- ${err[1].toFixed(3)}  corr = ${(cov[0][1]/err[0]/err[1]).toFixed(3)}` : ''));
  console.log(`alpha0 = ${(p[0]/(I_REF*o.f)).toFixed(4)} A^-1   DIR = ${m.DIR.toFixed(3)} (L_d = ${(m.DIR*0.070).toFixed(3)} m)   Z0 = ${m.Z0.toFixed(4)}   D_sat = ${(BASE/m.Z0).toFixed(2)} px`);
  console.log(`chi2 = ${chi2.toFixed(3)} (${o.sets === 'both' ? 16 : 8} pts)   absolute baseline with G1=10.779, DIR=${m.DIR.toFixed(2)}: ${(K_PIX*(m.DIR+0.5)*m.Z0).toFixed(2)} px`);
  console.log(" I0   Dc0    dPar_dig dPar_fit | dAnti_dig dAnti_fit strict  w_ret");
  I0.forEach((I, i) => console.log(`${I.toFixed(2)} ${m.Dc0[i].toFixed(4)}  ${dPar[i].toFixed(2).padStart(6)} ${m.par[i].toFixed(3).padStart(8)} | ${dAnti[i].toFixed(2).padStart(7)} ${m.anti[i].toFixed(3).padStart(8)} ${m.strict[i].toFixed(3).padStart(7)}  ${m.w[i].toFixed(4)}`));
}
module.exports = { model, resid, fit, ssq, ki, solveDIR, Zpar, Zgeom, Zret, I0, dPar, dAnti, I_REF };
if (require.main !== module) return;
const mode = process.argv[2] || "all";
if (mode === 'all' || mode === 'main') {
  let o = { f: 1, dirMode: 'baseline', sets: 'both', rlc: true };
  report('f = 1  : Figure 12 method (check)', fit([0.06, 0.45], o), o);
  o = { f: 7, dirMode: 'baseline', sets: 'both', rlc: true };
  report('f = 7  : Figure 12 method (D_c1 + RLC, DIR from baseline, 16 pts)', fit([1.0, 0.1], o), o);
  o = { f: 7, dirMode: 'baseline', sets: 'par', rlc: false };
  report('f = 7  : parallel only, DIR from baseline (Table 33 row 4)', fit([1.0], o), o);
  o = { f: 7, dirMode: DIR_NEW, sets: 'par', rlc: false };
  report('f = 7  : parallel only, DIR = 5.7571 (Table 33 row 2, Appendix E)', fit([1.0], o), o);
}
if (mode === 'all' || mode === 'scan') {
  console.log("\n=== scan of SG0 divisor f, Figure 12 method (both sets, RLC free, DIR from baseline) ===");
  console.log("  f    D_c1    k_i         RLC     chi2   DIR   Z0");
  let start = [0.06, 0.45];
  for (const f of [1, 2, 3, 4, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10]) {
    const o = { f, dirMode: 'baseline', sets: 'both', rlc: true };
    const r = fit(start, o); start = r.p.slice();
    console.log(`${String(f).padStart(4)}  ${r.p[0].toFixed(4)}  ${ki(r.p[0]).toExponential(3)}  ${r.p[1].toFixed(3).padStart(6)}  ${r.chi2.toFixed(2).padStart(6)}  ${r.m.DIR.toFixed(2)}  ${r.m.Z0.toFixed(3)}`);
  }
}
