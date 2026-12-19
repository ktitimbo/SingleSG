// Writes model curves (Figure 12 method) as CSV for f = 1 and f = 7, plus data and parameter tables.
const fs = require('fs');
const { model, fit, ki, I0, dPar, dAnti, I_REF } = require('./fig12_scaled.js');
const grid = Array.from({ length: 371 }, (_, i) => +(i * 0.01).toFixed(2));
const cases = [
  { tag: 'f1', f: 1, label: 'SG0 field as measured (Figure 12)' },
  { tag: 'f7', f: 7, label: 'SG0 field divided by 7 (Revision F scaling)' },
];
const params = [['case', 'SG0_divisor_f', 'I_star_A', 'D_c1', 'D_c1_err_lin', 'RLC', 'RLC_err_lin', 'corr_Dc1_RLC',
  'alpha0_per_A', 'k_i', 'DIR', 'L_d_m', 'Z0_ex', 'D_sat_px', 'chi2_16pts']];
for (const c of cases) {
  const o = { f: c.f, dirMode: 'baseline', sets: 'both', rlc: true };
  const r = fit(c.f === 1 ? [0.06, 0.45] : [1.0, 0.25], o);
  const [D1, RLC] = r.p, m = model(r.p, { ...o, grid });
  params.push([c.tag, c.f, (I_REF * c.f).toFixed(5), D1.toFixed(5), r.err[0].toFixed(5), RLC.toFixed(4), r.err[1].toFixed(4),
    (r.cov[0][1] / r.err[0] / r.err[1]).toFixed(3), (D1 / (I_REF * c.f)).toFixed(5), ki(D1).toExponential(4),
    r.m.DIR.toFixed(4), (r.m.DIR * 0.070).toFixed(4), r.m.Z0.toFixed(5), (13 / r.m.Z0).toFixed(3), r.chi2.toFixed(4)]);
  const rows = [['I0_A', 'Dc0', 'w_ret', 'dD_parallel_px', 'D_parallel_px', 'dD_antiparallel_px', 'D_antiparallel_px',
    'dD_antiparallel_strict_px', 'D_antiparallel_strict_px']];
  grid.forEach((I, i) => rows.push([I.toFixed(2), m.Dc0[i].toFixed(6), m.w[i].toFixed(6),
    m.par[i].toFixed(5), (13 + m.par[i]).toFixed(5), m.anti[i].toFixed(5), (13 + m.anti[i]).toFixed(5),
    m.strict[i].toFixed(5), (13 + m.strict[i]).toFixed(5)]));
  fs.writeFileSync(`fit_curves_${c.tag}.csv`, rows.map(r => r.join(',')).join('\n') + '\n');
  console.log(`wrote fit_curves_${c.tag}.csv`, params[params.length - 1].join(' '));
}
fs.writeFileSync('fit_parameters.csv', params.map(r => r.join(',')).join('\n') + '\n');
const d = [['I0_A', 'dD_parallel_px', 'D_parallel_px', 'dD_antiparallel_px', 'D_antiparallel_px', 'sigma_px'],
  ['0.00', '0.00', '13.00', '0.00', '13.00', '']];
I0.forEach((I, i) => d.push([I.toFixed(2), dPar[i].toFixed(2), (13 + dPar[i]).toFixed(2), dAnti[i].toFixed(2), (13 + dAnti[i]).toFixed(2), '0.5']));
fs.writeFileSync('digitized_data.csv', d.map(r => r.join(',')).join('\n') + '\n');
