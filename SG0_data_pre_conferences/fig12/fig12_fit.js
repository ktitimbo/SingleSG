// Re-implementation of the double-stage CQD fit shown in Figure 12 (Sec. 15-17).
// Run: node fig12_fit.js
const I0 = [0.43, 0.90, 1.40, 1.86, 2.31, 2.75, 3.22, 3.60];           // A
const dPar = [0.50, 1.32, 2.03, 2.52, 3.02, 3.62, 4.28, 4.78];         // pixels
const dAnti = [0.00, -0.30, -0.55, -0.78, -1.02, -1.36, -1.72, -2.00];
const BASE = 13, I_STAR = 1.03869, K_PIX = 6.47, SIG = 0.5;

// Gauss-Legendre nodes/weights on [-1,1]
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
const integ = (f, a, b, X = GX, W = GW) => {
  let s = 0; const h = (b - a) / 2, m = (b + a) / 2;
  for (let i = 0; i < X.length; i++) s += W[i] * f(m + h * X[i]);
  return s * h;
};
const integSplit = (f, pts) => { let s = 0; for (let i = 0; i + 1 < pts.length; i++) s += integ(f, pts[i], pts[i+1]); return s; };

const T = (c, q, D) => { const t = Math.tanh(D); return (c + q*t) / (1 + q*c*t); };  // Eq. (145)

// exact normalized single-trajectory SG1 response, q1 = +1, Eqs. (204), (211)
function ztil(cin, D1, rho) {
  const C = Math.atanh(Math.max(-1 + 1e-15, Math.min(1 - 1e-15, cin)));
  const K = integ(l => (D1 + rho - l) * Math.tanh(C + l), 0, D1, HX, HW);
  return K / (rho * D1 + D1 * D1 / 2);
}
const Zpar = (D0, D1, rho) => 0.5 * integ(c => (1 + c) * ztil(T(c, 1, D0), D1, rho), -1, 1);       // (217)
const Zret = (D0, D1, rho) => 0.5 * integ(c => (1 + c) * ztil(-T(c, 1, D0), D1, rho), -1, 1);      // (251)
function Zgeom(D0, D1, rho) {                                                                        // (218)-(221)
  const k = Math.tanh(D0 / 2);
  return 0.5 * integSplit(c => {
    const Tp = T(c, 1, D0), Tm = T(c, -1, D0);
    const Lp = 1 + Math.min(c, -Tp), Lm = Math.max(0, -Tm - c);
    return Lp * ztil(-Tp, D1, rho) + (Lm > 0 ? Lm * ztil(-Tm, D1, rho) : 0);
  }, [-1, -k, k, 1]);
}
function solveDIR(D1) {                                   // baseline equation (249), bisection
  const g = DIR => K_PIX * (DIR + 0.5) * Zpar(0, D1, DIR * D1) - BASE;
  let a = 0.01, b = 200;
  for (let i = 0; i < 80; i++) { const m = (a + b) / 2; (g(a) * g(m) <= 0) ? b = m : a = m; }
  return (a + b) / 2;
}
function model([D1, RLC]) {
  const DIR = solveDIR(D1), rho = DIR * D1, Z0 = Zpar(0, D1, rho);
  const out = { DIR, Z0, par: [], anti: [], strict: [], w: [], Dc0: [] };
  for (const I of I0) {
    const D0 = D1 * I / I_STAR, w = 1 - Math.exp(-RLC * D0);                 // (254), (252)
    const zg = Zgeom(D0, D1, rho), zr = Zret(D0, D1, rho);
    out.Dc0.push(D0); out.w.push(w);
    out.par.push(BASE * (Zpar(D0, D1, rho) / Z0 - 1));                        // (241)
    out.anti.push(BASE * (((1 - w) * zg + w * zr) / Z0 - 1));                 // (253), (241)
    out.strict.push(BASE * (zg / Z0 - 1));
  }
  return out;
}
const resid = p => { const m = model(p); return [...m.par.map((v,i)=>(v-dPar[i])/SIG), ...m.anti.map((v,i)=>(v-dAnti[i])/SIG)]; };

// Levenberg-Marquardt, 2 parameters
let p = [0.06, 0.45], lam = 1e-3;
const ssq = r => r.reduce((s, v) => s + v*v, 0);
function jac(p) {
  const r0 = resid(p), J = r0.map(() => [0, 0]);
  for (let k = 0; k < 2; k++) { const h = 1e-6 * Math.max(1, Math.abs(p[k])); const q = p.slice(); q[k] += h;
    const r1 = resid(q); r1.forEach((v, i) => J[i][k] = (v - r0[i]) / h); }
  return [r0, J];
}
for (let it = 0; it < 40; it++) {
  const [r, J] = jac(p);
  const A = [[0,0],[0,0]], g = [0,0];
  J.forEach((row, i) => { for (let a = 0; a < 2; a++) { g[a] += row[a]*r[i]; for (let b = 0; b < 2; b++) A[a][b] += row[a]*row[b]; } });
  const M = [[A[0][0]*(1+lam), A[0][1]], [A[1][0], A[1][1]*(1+lam)]], det = M[0][0]*M[1][1]-M[0][1]*M[1][0];
  const step = [-( M[1][1]*g[0]-M[0][1]*g[1])/det, -(-M[1][0]*g[0]+M[0][0]*g[1])/det];
  const pn = [p[0]+step[0], p[1]+step[1]];
  if (ssq(resid(pn)) < ssq(r)) { p = pn; lam /= 3; if (Math.hypot(step[0]/p[0], step[1]/p[1]) < 1e-9) break; } else lam *= 5;
}
const [r, J] = jac(p);
const A = [[0,0],[0,0]]; J.forEach(row => { for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) A[a][b] += row[a]*row[b]; });
const det = A[0][0]*A[1][1]-A[0][1]*A[1][0], cov = [[A[1][1]/det, -A[0][1]/det], [-A[1][0]/det, A[0][0]/det]];
const e = [Math.sqrt(cov[0][0]), Math.sqrt(cov[1][1])];
const m = model(p);
const va = 600.5, ge = 1.76086e11, BL1 = 0.018931 * 0.070;
console.log(`D_c1 = ${p[0].toFixed(5)} +- ${e[0].toFixed(5)}   RLC = ${p[1].toFixed(4)} +- ${e[1].toFixed(4)}`);
console.log(`corr(D_c1,RLC) = ${(cov[0][1]/e[0]/e[1]).toFixed(3)}   alpha0 = ${(p[0]/I_STAR).toFixed(5)} +- ${(e[0]/I_STAR).toFixed(5)} A^-1`);
console.log(`DIR = ${m.DIR.toFixed(3)}  Z0_ex = ${m.Z0.toFixed(5)}  D_sat = ${(BASE/m.Z0).toFixed(2)} px`);
console.log(`SSR = ${(ssq(r)*SIG*SIG).toFixed(4)} px^2, chi2_red = ${(ssq(r)/14).toFixed(3)}`);
console.log(`k_i = ${(p[0]*va/(ge*BL1)).toExponential(4)} +- ${(e[0]*va/(ge*BL1)).toExponential(2)}`);
console.log(" I0   Dc0     dPar_fit dAnti_fit dAnti_strict w_ret");
I0.forEach((I, i) => console.log(`${I.toFixed(2)}  ${m.Dc0[i].toFixed(4)}  ${m.par[i].toFixed(3).padStart(7)} ${m.anti[i].toFixed(3).padStart(8)} ${m.strict[i].toFixed(3).padStart(10)}   ${m.w[i].toFixed(4)}`));
