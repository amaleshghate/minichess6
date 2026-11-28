// Compare the native engine (rules + NNUE eval) with the JS engine on random positions.
const MC = require('../web/engine.js'), SF = require('../web/search.js'), fs = require('fs'), cp = require('child_process');
const exe = process.argv[2] || 'native/mc6', net = process.argv[3] || 'nnue/nnue.json';
const nn = new SF.NNUE(JSON.parse(fs.readFileSync(net)));
let seed = 9; const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const cases = [];
for (let g = 0; g < 120; g++) {
  let p = MC.Pos.start(); const moves = [];
  const n = Math.floor(rand() * 70);
  for (let i = 0; i < n && !p.outcome(); i++) { const ms = p.legal(); const m = ms[Math.floor(rand() * ms.length)]; moves.push(MC.uci(m)); p = p.make(m); }
  const bd = new SF.Board(nn); bd.setup(MC.START_FEN, moves);
  cases.push({ moves, perft: p.outcome() ? null : MC.perft(p, 3), ev: bd.evaluate() });
}
let input = `setoption name EvalFile value ${net}\n`;
for (const c of cases) input += `position startpos moves ${c.moves.join(' ')}\neval\nperft 3\n`;
input += 'quit\n';
const out = cp.execFileSync(exe, [], { input }).toString().split('\n');
const evals = out.filter(l => l.startsWith('info string eval')).map(l => +l.split(' ')[3]);
const perfts = out.filter(l => l.startsWith('info string perft')).map(l => +l.split(' ')[5]);
let bad = 0, maxd = 0;
cases.forEach((c, i) => {
  maxd = Math.max(maxd, Math.abs(evals[i] - c.ev));
  if (c.perft !== null && perfts[i] !== c.perft) { bad++; console.log('perft mismatch', c.moves.join(' '), perfts[i], c.perft); }
});
console.log(`cases ${cases.length}  perft mismatches ${bad}  max |eval diff| ${maxd} cp`);
process.exit(bad || maxd > 1 ? 1 : 0);
