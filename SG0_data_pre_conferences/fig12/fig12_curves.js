// Dense model curves for the f = 1 and f = 7 Figure-12-method fits (absolute separation, px).
const { model } = require('./fig12_scaled.js');
const grid = Array.from({ length: 38 }, (_, i) => i * 0.1);
const out = {};
for (const [k, f, p] of [['f1', 1, [0.05927, 0.4657]], ['f7', 7, [1.0566, 0.258]]]) {
  const m = model(p, { f, dirMode: 'baseline', rlc: true, grid });
  out[k] = { par: m.par.map(v => +(13 + v).toFixed(3)), anti: m.anti.map(v => +(13 + v).toFixed(3)), strict: m.strict.map(v => +(13 + v).toFixed(3)) };
}
console.log(JSON.stringify({ grid: grid.map(v => +v.toFixed(2)), ...out }));
