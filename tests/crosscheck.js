const MC = require('../web/engine.js');
const fs = require('fs');
const data = JSON.parse(fs.readFileSync(__dirname + '/crosscheck.json'));
let bad = 0;
const ps = [1, 2, 3, 4].map(d => MC.perft(MC.Pos.start(), d));
if (JSON.stringify(ps) !== JSON.stringify(data.perft_start)) { bad++; console.log('perft mismatch', ps, data.perft_start); }
const net = new MC.Net(JSON.parse(fs.readFileSync(__dirname + '/random_weights.json')));
let maxErrL = 0, maxErrV = 0;
for (const c of data.cases) {
  let p = MC.Pos.start();
  for (const u of c.moves) p = p.make(p.legal().find(m => MC.uci(m) === u));
  if (p.fen() !== c.fen) { bad++; console.log('fen', p.fen(), c.fen); }
  const o = p.outcome();
  if ((o ? o.reason : null) !== c.outcome) { bad++; console.log('outcome', c.fen, o, c.outcome); }
  if (!o && MC.perft(p, 2) !== c.perft2) { bad++; console.log('perft2', c.fen); }
  const san = p.legal().map(m => p.san(m)).sort();
  const pySan = [...c.san].sort();
  if (JSON.stringify(san) !== JSON.stringify(pySan)) { bad++; console.log('san', c.fen, san, pySan); }
  const acts = p.legal().map(m => MC.actionOf(m, p.turn)).sort((a, b) => a - b);
  if (JSON.stringify(acts) !== JSON.stringify(c.actions)) { bad++; console.log('actions', c.fen); }
  const x = MC.encode(p, new Float32Array(16 * 36));
  for (let i = 0; i < x.length; i++) if (Math.abs(x[i] - c.planes[i]) > 1e-6) { bad++; console.log('planes', c.fen, i); break; }
  if (c.logits) {
    const r = net.forward(x);
    for (let i = 0; i < r.logits.length; i++) maxErrL = Math.max(maxErrL, Math.abs(r.logits[i] - c.logits[i]));
    maxErrV = Math.max(maxErrV, Math.abs(r.value - c.value));
  }
}
console.log('cases', data.cases.length, 'mismatches', bad, 'max |logit err|', maxErrL.toExponential(2), 'max |value err|', maxErrV.toExponential(2));
let t = Date.now(); const p0 = MC.Pos.start(); for (let i = 0; i < 200; i++) net.evaluate(p0);
console.log('JS eval ms', (Date.now() - t) / 200);
process.exit(bad || maxErrL > 1e-3 || maxErrV > 1e-4 ? 1 : 0);
