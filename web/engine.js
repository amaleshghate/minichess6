/* MiniChess6 engine: rules (6x6, no rooks, no castling, single-step pawns, promotion to
   Q/B/N), AlphaZero network + MCTS, and the Stockfish-style alpha-beta + NNUE engine. Runs in the page, in a Web Worker and in Node (for tests).
   Must stay in step with minichess/game.py, encode.py and mcts.py. */
'use strict';
const MC = (() => {
  const S = 6, NSQ = 36;
  const PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6;
  const WHITE = 1, BLACK = -1;
  const PCH = '.PNBRQK';
  const PROMOS = [QUEEN, BISHOP, KNIGHT];
  const START_FEN = 'nbqkbn/pppppp/6/6/PPPPPP/NBQKBN w - - 0 1';
  const DIRS = [[0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1]];
  const KN = [[1, 2], [2, 1], [2, -1], [1, -2], [-1, -2], [-2, -1], [-2, 1], [-1, 2]];
  const sqOf = (f, r) => r * S + f;
  const on = (f, r) => f >= 0 && f < S && r >= 0 && r < S;
  const sqName = s => 'abcdef'[s % S] + (Math.floor(s / S) + 1);
  const parseSq = n => sqOf('abcdef'.indexOf(n[0]), +n[1] - 1);

  const RAYS = [], KNT = [], KGT = [], PATT = [[], []];
  for (let s = 0; s < NSQ; s++) {
    const f = s % S, r = Math.floor(s / S);
    RAYS.push(DIRS.map(([df, dr]) => { const a = []; let x = f + df, y = r + dr; while (on(x, y)) { a.push(sqOf(x, y)); x += df; y += dr; } return a; }));
    KGT.push(DIRS.filter(([df, dr]) => on(f + df, r + dr)).map(([df, dr]) => sqOf(f + df, r + dr)));
    KNT.push(KN.filter(([df, dr]) => on(f + df, r + dr)).map(([df, dr]) => sqOf(f + df, r + dr)));
    PATT[0].push([-1, 1].filter(df => on(f + df, r - 1)).map(df => sqOf(f + df, r - 1)));
    PATT[1].push([-1, 1].filter(df => on(f + df, r + 1)).map(df => sqOf(f + df, r + 1)));
  }
  const ROOK_RAYS = RAYS.map(rs => [rs[0], rs[2], rs[4], rs[6]]);
  const BISHOP_RAYS = RAYS.map(rs => [rs[1], rs[3], rs[5], rs[7]]);

  const mFrom = m => m & 63, mTo = m => (m >> 6) & 63, mPromo = m => m >> 12;
  const mk = (f, t, p = 0) => f | (t << 6) | (p << 12);
  const uci = m => sqName(mFrom(m)) + sqName(mTo(m)) + (mPromo(m) ? PCH[mPromo(m)].toLowerCase() : '');

  function attacked(b, sq, by) {
    for (const s of PATT[by === WHITE ? 0 : 1][sq]) if (b[s] === by * PAWN) return true;
    for (const s of KNT[sq]) if (b[s] === by * KNIGHT) return true;
    for (const s of KGT[sq]) if (b[s] === by * KING) return true;
    const q = by * QUEEN, rk = by * ROOK, bi = by * BISHOP;
    for (const ray of ROOK_RAYS[sq]) for (const s of ray) { const p = b[s]; if (p) { if (p === rk || p === q) return true; break; } }
    for (const ray of BISHOP_RAYS[sq]) for (const s of ray) { const p = b[s]; if (p) { if (p === bi || p === q) return true; break; } }
    return false;
  }

  class Pos {
    constructor(board, turn, ep = -1, halfmove = 0, fullmove = 1, prev = null) {
      this.board = board; this.turn = turn; this.ep = ep; this.halfmove = halfmove;
      this.fullmove = fullmove; this.prev = prev; this._legal = null; this._out = undefined;
      let k = turn === WHITE ? 'w' : 'b';
      for (let i = 0; i < NSQ; i++) k += String.fromCharCode(72 + board[i]);
      this.key = k + (this.epRelevant() ? ep : -1);
    }
    static fromFen(fen) {
      const parts = fen.trim().split(/\s+/), rows = parts[0].split('/');
      if (rows.length !== S) throw new Error('need 6 ranks');
      const b = new Int8Array(NSQ);
      rows.forEach((row, i) => {
        const r = S - 1 - i; let f = 0;
        for (const ch of row) {
          if (/\d/.test(ch)) f += +ch;
          else { const t = PCH.indexOf(ch.toUpperCase()); if (t < 1) throw new Error('bad piece ' + ch); b[sqOf(f, r)] = ch === ch.toUpperCase() ? t : -t; f++; }
        }
        if (f !== S) throw new Error('bad rank ' + row);
      });
      const turn = parts[1] === 'b' ? BLACK : WHITE;
      const ep = -1; // no en passant in this variant
      return new Pos(b, turn, ep, +(parts[4] || 0), +(parts[5] || 1));
    }
    static start() { return Pos.fromFen(START_FEN); }
    fen() {
      const rows = [];
      for (let r = S - 1; r >= 0; r--) {
        let row = '', e = 0;
        for (let f = 0; f < S; f++) {
          const p = this.board[sqOf(f, r)];
          if (!p) { e++; continue; }
          if (e) { row += e; e = 0; }
          row += p > 0 ? PCH[p] : PCH[-p].toLowerCase();
        }
        if (e) row += e;
        rows.push(row);
      }
      return `${rows.join('/')} ${this.turn === WHITE ? 'w' : 'b'} - ${this.ep >= 0 ? sqName(this.ep) : '-'} ${this.halfmove} ${this.fullmove}`;
    }
    epRelevant() {
      if (this.ep < 0) return false;
      for (const s of PATT[this.turn === WHITE ? 0 : 1][this.ep]) if (this.board[s] === this.turn * PAWN) return true;
      return false;
    }
    pseudo() {
      const b = this.board, t = this.turn, mv = [];
      const last = t === WHITE ? S - 1 : 0, step = S * t;
      for (let sq = 0; sq < NSQ; sq++) {
        const p = b[sq] * t;
        if (p <= 0) continue;
        if (p === PAWN) {
          const f = sq % S, to = sq + step;
          if (to < 0 || to >= NSQ) continue;
          if (b[to] === 0) {
            if (((to / S) | 0) === last) for (const pr of PROMOS) mv.push(mk(sq, to, pr));
            else mv.push(mk(sq, to));
          }
          for (const df of [-1, 1]) {
            if (f + df < 0 || f + df >= S) continue;
            const c = to + df;
            if (b[c] * t < 0) {
              if (((c / S) | 0) === last) for (const pr of PROMOS) mv.push(mk(sq, c, pr));
              else mv.push(mk(sq, c));
            }
          }
        } else if (p === KNIGHT || p === KING) {
          for (const to of (p === KNIGHT ? KNT : KGT)[sq]) if (b[to] * t <= 0) mv.push(mk(sq, to));
        } else {
          const rays = p === BISHOP ? BISHOP_RAYS[sq] : p === ROOK ? ROOK_RAYS[sq] : RAYS[sq];
          for (const ray of rays) for (const to of ray) { const q = b[to] * t; if (q > 0) break; mv.push(mk(sq, to)); if (q < 0) break; }
        }
      }
      return mv;
    }
    apply(m) {
      const b = Int8Array.from(this.board), f = mFrom(m), to = mTo(m), pr = mPromo(m);
      const p = b[f], cap = b[to];
      b[to] = p; b[f] = 0;
      let ep = -1, irr = cap !== 0;
      if (p === PAWN || p === -PAWN) {
        irr = true;
        if (pr) b[to] = pr * this.turn;
      }
      return [b, ep, irr];
    }
    legal() {
      if (!this._legal) {
        const k = KING * this.turn;
        this._legal = this.pseudo().filter(m => { const [b] = this.apply(m); return !attacked(b, b.indexOf(k), -this.turn); });
      }
      return this._legal;
    }
    make(m) {
      const [b, ep, irr] = this.apply(m);
      return new Pos(b, -this.turn, ep, irr ? 0 : this.halfmove + 1, this.fullmove + (this.turn === BLACK ? 1 : 0), this);
    }
    inCheck() { return attacked(this.board, this.board.indexOf(KING * this.turn), -this.turn); }
    repetitions() {
      let c = 1, q = this.prev, i = 1;
      while (q && i <= this.halfmove) { if (q.key === this.key) c++; q = q.prev; i++; }
      return c;
    }
    insufficient() {
      const minors = [];
      for (let s = 0; s < NSQ; s++) {
        const a = Math.abs(this.board[s]);
        if (!a || a === KING) continue;
        if (a === PAWN || a === ROOK || a === QUEEN) return false;
        minors.push([a, s]);
      }
      if (minors.length <= 1) return true;
      if (minors.every(([a]) => a === BISHOP)) return new Set(minors.map(([, s]) => (s % S + ((s / S) | 0)) % 2)).size === 1;
      return false;
    }
    /* null while the game goes on, else {result: 1|0|-1 (white's view), reason} */
    outcome() {
      if (this._out !== undefined) return this._out;
      let o = null;
      if (!this.legal().length) o = this.inCheck() ? { result: -this.turn, reason: 'checkmate' } : { result: 0, reason: 'stalemate' };
      else if (this.insufficient()) o = { result: 0, reason: 'insufficient material' };
      else if (this.halfmove >= 100) o = { result: 0, reason: 'fifty-move rule' };
      else if (this.repetitions() >= 3) o = { result: 0, reason: 'threefold repetition' };
      return (this._out = o);
    }
    san(m) {
      const f = mFrom(m), to = mTo(m), pr = mPromo(m), p = Math.abs(this.board[f]);
      const cap = this.board[to] !== 0;
      let s;
      if (p === PAWN) s = (cap ? sqName(f)[0] + 'x' : '') + sqName(to) + (pr ? '=' + PCH[pr] : '');
      else {
        s = PCH[p];
        const others = this.legal().filter(o => o !== m && mTo(o) === to && Math.abs(this.board[mFrom(o)]) === p);
        if (others.length) {
          const sameF = others.some(o => mFrom(o) % S === f % S), sameR = others.some(o => ((mFrom(o) / S) | 0) === ((f / S) | 0));
          s += !sameF ? sqName(f)[0] : !sameR ? sqName(f)[1] : sqName(f);
        }
        s += (cap ? 'x' : '') + sqName(to);
      }
      const n = this.make(m);
      if (n.inCheck()) s += n.legal().length ? '+' : '#';
      return s;
    }
  }

  function perft(p, d) {
    if (d === 0) return 1;
    const ms = p.legal();
    if (d === 1) return ms.length;
    let n = 0;
    for (const m of ms) n += perft(p.make(m), d - 1);
    return n;
  }

  /* ---------------- encoding (see encode.py) ---------------- */
  const NUM_PLANES = 16, NUM_ACTIONS = 57 * NSQ;
  const FLIP = Array.from({ length: NSQ }, (_, s) => (S - 1 - ((s / S) | 0)) * S + s % S);
  const UNDER = { [ROOK]: 0, [BISHOP]: 1, [KNIGHT]: 2 };
  function actionOf(m, turn) {
    let f = mFrom(m), t = mTo(m);
    const pr = mPromo(m);
    if (turn !== WHITE) { f = FLIP[f]; t = FLIP[t]; }
    const df = t % S - f % S, dr = ((t / S) | 0) - ((f / S) | 0);
    let plane;
    if (pr in UNDER) plane = 48 + (df + 1) * 3 + UNDER[pr];
    else {
      const ki = KN.findIndex(([a, b]) => a === df && b === dr);
      if (ki >= 0) plane = 40 + ki;
      else plane = DIRS.findIndex(([a, b]) => a === Math.sign(df) && b === Math.sign(dr)) * 5 + Math.max(Math.abs(df), Math.abs(dr)) - 1;
    }
    return plane * NSQ + f;
  }
  function encode(pos, x) {
    x.fill(0);
    const t = pos.turn, flip = t !== WHITE, b = pos.board;
    for (let s = 0; s < NSQ; s++) {
      const p = b[s];
      if (!p) continue;
      const ps = flip ? FLIP[s] : s;
      x[(p * t > 0 ? Math.abs(p) - 1 : 5 + Math.abs(p)) * NSQ + ps] = 1;
    }
    if (pos.ep >= 0) x[12 * NSQ + (flip ? FLIP[pos.ep] : pos.ep)] = 1;
    const rep = pos.halfmove >= 4 && pos.repetitions() >= 2 ? 1 : 0;
    const hm = Math.min(pos.halfmove, 100) / 100;
    for (let s = 0; s < NSQ; s++) { x[13 * NSQ + s] = rep; x[14 * NSQ + s] = hm; x[15 * NSQ + s] = 1; }
    return x;
  }

  /* ---------------- network (BatchNorm already folded) ---------------- */
  function b64f32(str) {
    let bin;
    if (typeof atob === 'function') bin = atob(str);
    else bin = Buffer.from(str, 'base64').toString('binary');
    const u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return new Float32Array(u.buffer);
  }
  class Net {
    constructor(json) {
      if (json.format !== 'minichess6-az-v1') throw new Error('not a MiniChess6 weight file');
      this.config = json.config;
      this.layers = {};
      let params = 0;
      for (const L of json.layers) {
        const l = Object.assign({}, L, { w: b64f32(L.w), b: b64f32(L.b) });
        params += l.w.length + l.b.length;
        this.layers[L.name] = l;
      }
      this.params = params;
      this.blocks = json.blocks;
      const C = json.config.channels;
      this.maxK = Math.max(NUM_PLANES, C) * 9;
      this.col = new Float32Array(this.maxK * NSQ);
      this.a = new Float32Array(C * NSQ); this.t = new Float32Array(C * NSQ); this.u = new Float32Array(C * NSQ);
      this.pbuf = new Float32Array(57 * NSQ); this.vbuf = new Float32Array(4 * NSQ);
      this.x = new Float32Array(NUM_PLANES * NSQ);
      // neighbour table for 3x3 im2col with zero padding
      this.nb = new Int16Array(9 * NSQ);
      for (let k = 0; k < 9; k++) for (let s = 0; s < NSQ; s++) {
        const f = s % S + (k % 3) - 1, r = ((s / S) | 0) + ((k / 3) | 0) - 1;
        this.nb[k * NSQ + s] = on(f, r) ? sqOf(f, r) : -1;
      }
    }
    conv(l, inp, out, residual) {
      // im2col into square-major layout (col[s*KK + j]), then 4 squares at a time dot products
      const { out: O, in: I, k: K } = l, W = l.w, B = l.b, col = this.col;
      const KK = I * K * K;
      if (K === 3) {
        const nb = this.nb;
        for (let s = 0; s < NSQ; s++) {
          const cb = s * KK;
          for (let i = 0; i < I; i++) {
            const ib = i * NSQ, jb = cb + i * 9;
            for (let k = 0; k < 9; k++) { const n = nb[k * NSQ + s]; col[jb + k] = n >= 0 ? inp[ib + n] : 0; }
          }
        }
      } else {
        for (let s = 0; s < NSQ; s++) for (let i = 0; i < I; i++) col[s * KK + i] = inp[i * NSQ + s];
      }
      for (let o = 0; o < O; o++) {
        const wb = o * KK, ob = o * NSQ, bias = B[o];
        for (let s = 0; s < NSQ; s += 4) {
          const c0 = s * KK, c1 = c0 + KK, c2 = c1 + KK, c3 = c2 + KK;
          let a0 = bias, a1 = bias, a2 = bias, a3 = bias;
          for (let j = 0; j < KK; j++) {
            const w = W[wb + j];
            a0 += w * col[c0 + j]; a1 += w * col[c1 + j]; a2 += w * col[c2 + j]; a3 += w * col[c3 + j];
          }
          out[ob + s] = a0; out[ob + s + 1] = a1; out[ob + s + 2] = a2; out[ob + s + 3] = a3;
        }
        if (residual) for (let s = 0; s < NSQ; s++) out[ob + s] += residual[ob + s];
        if (l.relu || residual) for (let s = 0; s < NSQ; s++) if (out[ob + s] < 0) out[ob + s] = 0;
      }
    }
    /* returns {logits: Float32Array(2052), value: number in [-1,1] (side to move)} */
    forward(x) {
      const L = this.layers;
      let a = this.a, t = this.t, u = this.u;
      this.conv(L.stem, x, a);
      for (let i = 0; i < this.blocks; i++) {
        this.conv(L['block' + i + '.conv1'], a, t);
        this.conv(L['block' + i + '.conv2'], t, u, a);
        [a, u] = [u, a];
      }
      this.conv(L['policy.conv'], a, t);
      this.conv(L['policy.out'], t, this.pbuf);
      this.conv(L['value.conv'], a, this.vbuf);
      const f1 = L['value.fc1'], f2 = L['value.fc2'];
      const h = new Float32Array(f1.out);
      for (let o = 0; o < f1.out; o++) {
        let s = f1.b[o];
        for (let i = 0; i < f1.in; i++) s += f1.w[o * f1.in + i] * this.vbuf[i];
        h[o] = s > 0 ? s : 0;
      }
      let v = f2.b[0];
      for (let i = 0; i < f2.in; i++) v += f2.w[i] * h[i];
      return { logits: this.pbuf, value: Math.tanh(v) };
    }
    evaluate(pos) {
      const { logits, value } = this.forward(encode(pos, this.x));
      const ms = pos.legal();
      const l = ms.map(m => logits[actionOf(m, pos.turn)]);
      const mx = Math.max(...l);
      const e = l.map(v => Math.exp(v - mx)), sum = e.reduce((p, c) => p + c, 0);
      return { priors: e.map(v => v / sum), value };
    }
  }

  /* ---------------- MCTS (PUCT, see mcts.py) ---------------- */
  class Node {
    constructor(pos) {
      this.pos = pos; this.moves = null; this.n = 0; this.v = 0;
      const o = pos.outcome();
      this.terminal = o ? o.result * pos.turn : null;
    }
    expand(priors, value) {
      this.moves = this.pos.legal(); const k = this.moves.length;
      this.P = Float64Array.from(priors); this.N = new Int32Array(k); this.W = new Float64Array(k);
      this.children = new Array(k).fill(null); this.v = value;
    }
  }
  class MCTS {
    constructor(net, opts = {}) {
      this.net = net; this.cpuct = opts.cpuct ?? 1.5; this.fpu = opts.fpu ?? 0.25;
    }
    pick(node) {
      const c = this.cpuct * Math.sqrt(node.n + 1), fpu = node.v - this.fpu;
      let best = -1e9, bi = 0;
      for (let i = 0; i < node.P.length; i++) {
        const n = node.N[i];
        const s = (n ? node.W[i] / n : fpu) + c * node.P[i] / (1 + n);
        if (s > best) { best = s; bi = i; }
      }
      return bi;
    }
    simulate(root) {
      let node = root; const path = [];
      while (node.terminal === null && node.moves) {
        const i = this.pick(node);
        path.push([node, i]);
        if (!node.children[i]) node.children[i] = new Node(node.pos.make(node.moves[i]));
        node = node.children[i];
      }
      let v;
      if (node.terminal !== null) v = node.terminal;
      else { const e = this.net.evaluate(node.pos); node.expand(e.priors, e.value); v = e.value; }
      for (let j = path.length - 1; j >= 0; j--) {
        const [nd, i] = path[j];
        v = -v; nd.N[i]++; nd.W[i] += v; nd.n++;
      }
    }
    /* Run sims on root; onProgress(stats) called every `every` sims. */
    search(root, sims, onProgress, every = 50) {
      if (root.terminal !== null) return root;
      if (!root.moves) { const e = this.net.evaluate(root.pos); root.expand(e.priors, e.value); }
      for (let s = 1; s <= sims; s++) {
        this.simulate(root);
        if (onProgress && (s % every === 0 || s === sims)) onProgress(this.stats(root, s, sims));
      }
      return root;
    }
    stats(root, done, total) {
      const order = [...root.N.keys()].sort((a, b) => root.N[b] - root.N[a] || root.P[b] - root.P[a]);
      const tot = root.N.reduce((p, c) => p + c, 0) || 1;
      const lines = order.slice(0, 5).map(i => ({
        uci: uci(root.moves[i]), san: root.pos.san(root.moves[i]), visits: root.N[i],
        share: root.N[i] / tot, prior: root.P[i], q: root.N[i] ? root.W[i] / root.N[i] : null,
      }));
      const best = order[0];
      const q = root.N[best] ? root.W[best] / root.N[best] : root.v; // side to move's view
      return { done, total, lines, value: q, turn: root.pos.turn, netValue: root.v };
    }
  }
  /* pick a move index from visits; temperature > 0 samples (only among moves with >= 25% of best) */
  function chooseMove(root, temperature = 0, rand = Math.random) {
    const N = Array.from(root.N), mx = Math.max(...N);
    if (temperature <= 0) {
      let bi = 0, bq = -1e9;
      N.forEach((n, i) => { if (n === mx) { const q = n ? root.W[i] / n : -1; if (q > bq) { bq = q; bi = i; } } });
      return bi;
    }
    const w = N.map(n => (n >= 0.25 * mx ? Math.pow(n, 1 / temperature) : 0));
    let r = rand() * w.reduce((p, c) => p + c, 0);
    for (let i = 0; i < w.length; i++) { r -= w[i]; if (r <= 0) return i; }
    return N.indexOf(mx);
  }

  return { S, NSQ, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, WHITE, BLACK, PCH, START_FEN,
    Pos, Net, MCTS, Node, perft, encode, actionOf, chooseMove, uci, sqName, parseSq,
    mFrom, mTo, mPromo, mk, NUM_PLANES, NUM_ACTIONS };
})();
if (typeof module !== 'undefined') module.exports = MC;
