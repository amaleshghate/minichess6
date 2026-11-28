const MC = require('../web/engine.js'), SF = require('../web/search.js');
// 1) move generation: Board (make/unmake) vs Pos on random positions
let bad = 0;
let seed = 1; const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
for (let g = 0; g < 300; g++) {
  let p = MC.Pos.start(); const moves = [];
  const n = Math.floor(rand() * 70);
  for (let i = 0; i < n && !p.outcome(); i++) { const ms = p.legal(); const m = ms[Math.floor(rand() * ms.length)]; moves.push(MC.uci(m)); p = p.make(m); }
  const bd = new SF.Board(); bd.setup(MC.START_FEN, moves);
  if (p.outcome()) continue;
  const a = MC.perft(p, 3), b = SF.perft(bd, 3);
  if (a !== b) { bad++; if (bad < 4) console.log('perft mismatch', p.fen(), a, b); }
  if (bd.inCheck() !== p.inCheck()) bad++;
  if ((bd.repetitionCount() >= 3) !== (p.repetitions() >= 3)) { bad++; console.log('rep'); }
}
const bd0 = new SF.Board(); bd0.setup(MC.START_FEN);
console.log('perft start', [1, 2, 3, 4, 5].map(d => SF.perft(bd0, d)).join(' '), '| movegen mismatches', bad);
// 2) tactics: mate in 1 / mate in 2 / win a piece
const tests = [
  ['k5/6/1K4/6/6/2Q3 w - - 0 1', 'mate in 1'],
  ['3k2/6/3K2/6/6/Q5 w - - 0 1', 'mate in 1 (Qa6#? or similar)'],
  ['2k3/6/2K3/6/6/1Q4 w - - 0 1', 'mate'],
];
for (const [fen, name] of tests) {
  const b = new SF.Board(); b.setup(fen); const s = new SF.Search(b, 18);
  const r = s.think({ maxDepth: 12 });
  console.log(name.padEnd(30), 'best', MC.uci(r.move), 'score', SF.scoreText(r.score), 'depth', r.depth);
}
// 3) speed from the start position and a middlegame
for (const fen of [MC.START_FEN, 'n1qkbn/1pp1pp/p2p2/2P3/PP1PPP/NBQKBN b - - 0 6']) {
  const b = new SF.Board(); b.setup(fen); const s = new SF.Search(b, 20);
  const r = s.think({ timeMs: 3000, onIter: it => {} });
  console.log(fen.split(' ')[0], 'depth', r.depth, 'nodes', r.nodes, 'knps', Math.round(r.nodes / r.ms), 'best', MC.uci(r.move), 'score', r.score, 'pv', r.pv.map(MC.uci).join(' '));
}
