/* Engine-vs-engine match (Node.js).

   node web/match.js --a nnue/nnue.json --b hce --games 40 --ms 200

   Engines: "hce" (hand-crafted evaluation) or a path to NNUE weights. Each random opening
   (4-8 random plies) is played twice with colours swapped. Reports score and Elo difference. */
'use strict';
const fs = require('fs');
const MC = require('./engine.js'), SF = require('./search.js');
const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const GAMES = +(args.games || 20), MS = +(args.ms || 200), NODES = +(args.nodes || 0), DEPTH = +(args.depth || 0);
let seed = +(args.seed || 5) * 104729 + 7;
const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
const mkEngine = spec => {
  const nn = spec === 'hce' ? null : new SF.NNUE(JSON.parse(fs.readFileSync(spec)));
  const bd = new SF.Board(nn);
  return { name: spec, bd, s: new SF.Search(bd, 19) };
};
const A = mkEngine(args.a || 'hce'), B = mkEngine(args.b || 'hce');

function openingMoves() {
  let p = MC.Pos.start();
  const moves = [], n = 4 + Math.floor(rand() * 5);
  for (let i = 0; i < n; i++) {
    const ms = p.legal();
    const m = ms[Math.floor(rand() * ms.length)];
    moves.push(MC.uci(m)); p = p.make(m);
    if (p.outcome()) return openingMoves();
  }
  return moves;
}

function play(white, black, opening) {
  const moves = opening.slice();
  let p = MC.Pos.start();
  for (const u of moves) p = p.make(p.legal().find(m => MC.uci(m) === u));
  white.s.clear(); black.s.clear();
  let adj = 0;
  for (let ply = 0; ply < 250; ply++) {
    const o = p.outcome();
    if (o) return { result: o.result, reason: o.reason, plies: moves.length };
    const e = p.turn === 1 ? white : black;
    e.bd.setup(MC.START_FEN, moves);
    const r = e.s.think({ timeMs: MS || undefined, maxNodes: NODES || undefined, maxDepth: DEPTH || undefined });
    if (Math.abs(r.score) >= 1000) adj++; else adj = 0;
    if (adj >= 8) return { result: (r.score > 0 ? 1 : -1) * p.turn, reason: 'adjudicated', plies: moves.length };
    moves.push(MC.uci(r.move));
    p = p.make(r.move);
  }
  return { result: 0, reason: 'max plies', plies: moves.length };
}

let w = 0, d = 0, l = 0;
const t0 = Date.now(), reasons = {};
for (let g = 0; g < GAMES; g += 2) {
  const op = openingMoves();
  for (const aWhite of [true, false]) {
    if (g + (aWhite ? 0 : 1) >= GAMES) break;
    const r = aWhite ? play(A, B, op) : play(B, A, op);
    const ra = aWhite ? r.result : -r.result;
    if (ra > 0) w++; else if (ra < 0) l++; else d++;
    reasons[r.reason] = (reasons[r.reason] || 0) + 1;
  }
  const n = w + d + l, sc = (w + d / 2) / n;
  const elo = sc <= 0 ? -999 : sc >= 1 ? 999 : -400 * Math.log10(1 / sc - 1);
  console.log(`${n} games  ${A.name} vs ${B.name}: +${w} =${d} -${l}  score ${(100 * sc).toFixed(1)}%  Elo ${elo >= 0 ? '+' : ''}${elo.toFixed(0)}  ${((Date.now() - t0) / 1000).toFixed(0)}s  ${JSON.stringify(reasons)}`);
}
