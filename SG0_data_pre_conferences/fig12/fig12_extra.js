// Extra diagnostics for the f = 7 case: chi2 profile in D_c1 and the slope-capacity function g(D_c1).
const { model, resid, fit, ssq, ki, solveDIR, Zpar, I_REF } = require('./fig12_scaled.js');
// 1) profile chi2 over D_c1 (RLC re-optimized) for Figure-12 method, f = 7
const o = { f: 7, dirMode: 'baseline', sets: 'both', rlc: true };
console.log("profile, f=7, both sets: D_c1  k_i  chi2_min(RLC)");
for (const D1 of [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 2.0]) {
  let best = 1e9, bR = 0;
  for (let R = 0.0; R <= 0.6; R += 0.01) { const c = ssq(resid([D1, R], o)); if (c < best) { best = c; bR = R; } }
  console.log(`${D1.toFixed(2)}  ${ki(D1).toExponential(2)}  ${best.toFixed(3)}  RLC=${bR.toFixed(2)}`);
}
// 2) slope capacity: initial slope of parallel curve per unit SG0 dose, relative to baseline
console.log("\nD_c1   DIR    Z0     g = (dZpar/dDc0)/Z0   g*D_c1   => max f reachable for measured slope");
const slope = 1.322; // px/A, measured
for (const D1 of [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2, 3, 5]) {
  const DIR = solveDIR(D1), rho = DIR*D1, Z0 = Zpar(0, D1, rho), h = 1e-4;
  const g = (Zpar(h, D1, rho) - Z0) / h / Z0;
  // dDeltaD/dI0 = 13 * g * D1 / (I_REF f)  -> f = 13 g D1 / (I_REF * slope)
  console.log(`${D1.toFixed(2).padStart(5)}  ${DIR.toFixed(2)}  ${Z0.toFixed(3)}  ${g.toFixed(3).padStart(8)}  ${(g*D1).toFixed(3)}   f = ${(13*g*D1/(I_REF*slope)).toFixed(2)}`);
}
