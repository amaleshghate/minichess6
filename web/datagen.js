/* Self-play data generation for NNUE training (run with Node.js).

   node web/datagen.js --games 500 --depth 9 --nodes 20000 --seed 1 --out data/sf_r1_a.txt [--nnue nnue.json] [--random-p 0.02]

   Each game starts with a few random moves for variety, then the engine plays itself.
   Every quiet position (side to move not in check, best move not a capture/promotion)
   is written with the search score and, once the game ends, the result:
       <36-char board, rank 1 first> <w|b> <score cp, side to move's view> <result for white: 1|0.5|0>   */
'use strict';
const fs = require('fs');
const MC = require('./engine.js'), SF = require('./search.js');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const GAMES = +(args.games || 100), DEPTH = +(args.depth || 9), NODES = +(args.nodes || 20000), RANDOM_P = +(args['random-p'] || 0);
let seed = +(args.seed || 1) * 7919 + 13;
const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
const nnue = args.nnue ? new SF.NNUE(JSON.parse(fs.readFileSync(args.nnue))) : null;
const out = fs.openSync(args.out || 'data/sf.txt', 'a');
const CH = { 0: '.', 1: 'P', 2: 'N', 3: 'B', 4: 'R', 5: 'Q', 6: 'K', '-1': 'p', '-2': 'n', '-3': 'b', '-4': 'r', '-5': 'q', '-6': 'k' };

const bd = new SF.Board(nnue), search = new SF.Search(bd, 18);
const t0 = Date.now();
let total = 0;
for (let g = 0; g < GAMES; g++) {
  search.clear();
  bd.setup(MC.START_FEN);
  const recs = [];
  let result = null, ply = 0, adj = 0;
  const nRandom = 2 + Math.floor(rand() * 9);
  for (; ply < 300; ply++) {
    const legal = search.rootMoves();
    if (!legal.length) { result = bd.inCheck() ? (bd.stm === 1 ? 0 : 1) : 0.5; break; }
    if (bd.hm >= 100 || bd.insufficient() || bd.repetitionCount() >= 3) { result = 0.5; break; }
    let m;
    if (ply < nRandom) m = legal[Math.floor(rand() * legal.length)];
    else {
      const r = search.think({ maxDepth: DEPTH, maxNodes: NODES });
      m = r.move;
      const quiet = bd.b[(m >> 6) & 63] === 0 && !(m >> 12);
      if (quiet && !bd.inCheck() && Math.abs(r.score) < 3000) {
        let s = '';
        for (let i = 0; i < 36; i++) s += CH[bd.b[i]];
        recs.push(`${s} ${bd.stm === 1 ? 'w' : 'b'} ${r.score}`);
      }
      // adjudicate clearly decided games (both sides agree for 6 plies)
      if (Math.abs(r.score) >= 1200) adj++; else adj = 0;
      if (adj >= 6) { const winStm = r.score > 0 ? bd.stm : -bd.stm; result = winStm === 1 ? 1 : 0; break; }
      if (RANDOM_P && rand() < RANDOM_P) m = legal[Math.floor(rand() * legal.length)];  // occasional random move for variety
    }
    if (!bd.make(m)) throw new Error('engine produced illegal move');
  }
  if (result === null) result = 0.5;
  if (recs.length) fs.writeSync(out, recs.map(r => r + ' ' + result).join('\n') + '\n');
  total += recs.length;
  if ((g + 1) % 10 === 0) console.log(`game ${g + 1}/${GAMES}  positions ${total}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
fs.closeSync(out);
console.log('done', total, 'positions');
