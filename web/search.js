/* MiniChess6 Stockfish-style engine: alpha-beta search + NNUE evaluation.
   Mutable board with make/unmake, Zobrist hashing, transposition table, iterative deepening,
   PVS, aspiration windows, null-move pruning, late-move reductions, futility pruning,
   killer/history ordering, quiescence search with check evasions.
   Evaluation: NNUE (efficiently updatable neural network) when weights are loaded,
   otherwise a hand-crafted evaluation (used to bootstrap the NNUE's training data). */
'use strict';
const SF = (() => {
  const M = typeof MC !== 'undefined' ? MC : require('./engine.js');
  const S = 6, NSQ = 36, PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6;
  const MATE = 30000, MATE_BOUND = 29000, INF = 32000, MAXPLY = 96, MAXH = 4096;
  const EXACT = 0, LOWER = 1, UPPER = 2, EVAL_MASK = (1 << 18) - 1;
  const on = (f, r) => f >= 0 && f < S && r >= 0 && r < S;
  const DIRS = [[0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1]];
  const KNM = [[1, 2], [2, 1], [2, -1], [1, -2], [-1, -2], [-2, -1], [-2, 1], [-1, 2]];
  const RAYS = [], KNT = [], KGT = [], PATT = [[], []], FLIP = [];
  for (let s = 0; s < NSQ; s++) {
    const f = s % S, r = (s / S) | 0;
    RAYS.push(DIRS.map(([df, dr]) => { const a = []; let x = f + df, y = r + dr; while (on(x, y)) { a.push(y * S + x); x += df; y += dr; } return a; }));
    KGT.push(DIRS.filter(([df, dr]) => on(f + df, r + dr)).map(([df, dr]) => (r + dr) * S + f + df));
    KNT.push(KNM.filter(([df, dr]) => on(f + df, r + dr)).map(([df, dr]) => (r + dr) * S + f + df));
    PATT[0].push([-1, 1].filter(df => on(f + df, r - 1)).map(df => (r - 1) * S + f + df));
    PATT[1].push([-1, 1].filter(df => on(f + df, r + 1)).map(df => (r + 1) * S + f + df));
    FLIP.push((S - 1 - r) * S + f);
  }
  const RR = RAYS.map(a => [a[0], a[2], a[4], a[6]]), BR = RAYS.map(a => [a[1], a[3], a[5], a[7]]);
  const VAL = [0, 100, 310, 320, 500, 900, 0];

  /* ---------------- Zobrist ---------------- */
  let seed = 0x9E3779B9;
  const rnd32 = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return seed | 0; };
  const ZLO = new Int32Array(13 * NSQ), ZHI = new Int32Array(13 * NSQ);
  for (let i = 0; i < 13 * NSQ; i++) { ZLO[i] = rnd32(); ZHI[i] = rnd32(); }
  const SIDE_LO = rnd32(), SIDE_HI = rnd32();

  /* ---------------- hand-crafted evaluation tables (white's view) ---------------- */
  const cen = (s, k) => Math.round(k * (3 - (Math.abs(s % S - 2.5) + Math.abs(((s / S) | 0) - 2.5))));
  const PST_MG = [], PST_EG = [];
  for (let p = 0; p <= 6; p++) { PST_MG.push(new Int16Array(NSQ)); PST_EG.push(new Int16Array(NSQ)); }
  const PAWN_ADV_MG = [0, 0, 6, 16, 38, 0], PAWN_ADV_EG = [0, 0, 14, 34, 75, 0];
  const PASSED_MG = [0, 0, 12, 28, 60, 0], PASSED_EG = [0, 0, 30, 70, 150, 0];
  for (let s = 0; s < NSQ; s++) {
    const r = (s / S) | 0;
    PST_MG[PAWN][s] = PAWN_ADV_MG[r] + cen(s, 3); PST_EG[PAWN][s] = PAWN_ADV_EG[r];
    PST_MG[KNIGHT][s] = cen(s, 12); PST_EG[KNIGHT][s] = cen(s, 8);
    PST_MG[BISHOP][s] = cen(s, 6); PST_EG[BISHOP][s] = cen(s, 5);
    PST_MG[ROOK][s] = cen(s, 2); PST_EG[ROOK][s] = cen(s, 2);
    PST_MG[QUEEN][s] = cen(s, 3); PST_EG[QUEEN][s] = cen(s, 6);
    PST_MG[KING][s] = r === 0 ? 0 : r === 1 ? -20 : -45; PST_EG[KING][s] = cen(s, 10);
  }
  const VMG = [0, 90, 310, 320, 480, 900, 0], VEG = [0, 120, 290, 310, 520, 920, 0];
  const PHASE = [0, 0, 1, 1, 2, 4, 0], PHASE_MAX = 16;

  /* ---------------- NNUE ---------------- */
  // feature index for perspective c (0 white, 1 black): (own?0:6 + type-1)*36 + square-from-c's-view
  const NFEAT = 12 * NSQ;
  function featIdx(c, piece, sq) {
    const own = (piece > 0) === (c === 0);
    const t = piece > 0 ? piece : -piece;
    return ((own ? 0 : 6) + t - 1) * NSQ + (c === 0 ? sq : FLIP[sq]);
  }
  function b64f32(str) {
    const bin = typeof atob === 'function' ? atob(str) : Buffer.from(str, 'base64').toString('binary');
    const u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return new Float32Array(u.buffer);
  }
  class NNUE {
    constructor(json) {
      if (json.format !== 'minichess6-nnue-v1') throw new Error('not a MiniChess6 NNUE weight file');
      this.H = json.H; this.L2 = json.L2; this.L3 = json.L3; this.scale = json.scale;
      this.w1 = b64f32(json.w1); this.b1 = b64f32(json.b1);
      this.w2 = b64f32(json.w2); this.b2 = b64f32(json.b2);
      this.w3 = b64f32(json.w3); this.b3 = b64f32(json.b3);
      this.w4 = b64f32(json.w4); this.b4 = b64f32(json.b4);
      this.p1 = json.p1 ? b64f32(json.p1) : new Float32Array(NFEAT);
      this.h1 = new Float64Array(2 * this.H); this.h2 = new Float64Array(this.L2); this.h3 = new Float64Array(this.L3);
      this.nzi = new Int32Array(2 * this.H);
      // transposed first dense layer (input-major) so zero inputs, common after clipped ReLU, are skipped
      const I2 = 2 * this.H;
      this.w2t = new Float64Array(I2 * this.L2);
      for (let o = 0; o < this.L2; o++) for (let i = 0; i < I2; i++) this.w2t[i * this.L2 + o] = this.w2[o * I2 + i];
      this.w3d = Float64Array.from(this.w3); this.b2d = Float64Array.from(this.b2);
      this.label = json.label || '';
      this.params = this.w1.length + this.b1.length + this.w2.length + this.b2.length + this.w3.length + this.b3.length + this.w4.length + 1 + this.p1.length;
    }
    /* acc: Float32Array holding [white persp H | black persp H]; psqW/psqB: PSQT sums per perspective;
       stm: 1/-1. Returns centipawns from the side to move's view */
    evaluate(acc, off, stm, psqW, psqB) {
      const H = this.H, h1 = this.h1, nzi = this.nzi;
      const a = stm === 1 ? off : off + H, b = stm === 1 ? off + H : off;
      let nz = 0;
      for (let i = 0; i < H; i++) {
        let x = acc[a + i];
        if (x > 0) { h1[nz] = x > 1 ? 1 : x; nzi[nz++] = i; }
      }
      for (let i = 0; i < H; i++) {
        let x = acc[b + i];
        if (x > 0) { h1[nz] = x > 1 ? 1 : x; nzi[nz++] = H + i; }
      }
      const w2t = this.w2t, h2 = this.h2, L2 = this.L2, b2 = this.b2d;
      if (L2 === 16) {
        let a0 = b2[0], a1 = b2[1], a2 = b2[2], a3 = b2[3], a4 = b2[4], a5 = b2[5], a6 = b2[6], a7 = b2[7],
          a8 = b2[8], a9 = b2[9], a10 = b2[10], a11 = b2[11], a12 = b2[12], a13 = b2[13], a14 = b2[14], a15 = b2[15];
        for (let k = 0; k < nz; k++) {
          const v = h1[k], w = nzi[k] << 4;
          a0 += v * w2t[w]; a1 += v * w2t[w + 1]; a2 += v * w2t[w + 2]; a3 += v * w2t[w + 3];
          a4 += v * w2t[w + 4]; a5 += v * w2t[w + 5]; a6 += v * w2t[w + 6]; a7 += v * w2t[w + 7];
          a8 += v * w2t[w + 8]; a9 += v * w2t[w + 9]; a10 += v * w2t[w + 10]; a11 += v * w2t[w + 11];
          a12 += v * w2t[w + 12]; a13 += v * w2t[w + 13]; a14 += v * w2t[w + 14]; a15 += v * w2t[w + 15];
        }
        h2[0] = a0; h2[1] = a1; h2[2] = a2; h2[3] = a3; h2[4] = a4; h2[5] = a5; h2[6] = a6; h2[7] = a7;
        h2[8] = a8; h2[9] = a9; h2[10] = a10; h2[11] = a11; h2[12] = a12; h2[13] = a13; h2[14] = a14; h2[15] = a15;
      } else {
        for (let o = 0; o < L2; o++) h2[o] = b2[o];
        for (let k = 0; k < nz; k++) { const v = h1[k], w = nzi[k] * L2; for (let o = 0; o < L2; o++) h2[o] += v * w2t[w + o]; }
      }
      for (let o = 0; o < L2; o++) { const x = h2[o]; h2[o] = x < 0 ? 0 : x > 1 ? 1 : x; }
      const w3 = this.w3d, h3 = this.h3;
      for (let o = 0; o < this.L3; o++) {
        let s = this.b3[o]; const wb = o * L2;
        for (let i = 0; i < L2; i++) s += w3[wb + i] * h2[i];
        h3[o] = s < 0 ? 0 : s > 1 ? 1 : s;
      }
      let y = this.b4[0] + (stm === 1 ? psqW - psqB : psqB - psqW) / 2;
      for (let i = 0; i < this.L3; i++) y += this.w4[i] * h3[i];
      return y * this.scale;
    }
  }

  /* ---------------- board ---------------- */
  class Board {
    constructor(nnue = null) {
      this.b = new Int8Array(NSQ); this.stm = 1; this.hm = 0; this.sp = 0;
      this.hLo = 0; this.hHi = 0; this.ksq = new Int8Array(2); this.cnt = new Int8Array(13);
      this.histLo = new Int32Array(MAXH); this.histHi = new Int32Array(MAXH);
      this.mvStack = new Int32Array(MAXH); this.capStack = new Int8Array(MAXH); this.pcStack = new Int8Array(MAXH); this.hmStack = new Int16Array(MAXH);
      this.setNNUE(nnue);
    }
    setNNUE(nnue) {
      this.nn = nnue;
      if (nnue) { this.H2 = 2 * nnue.H; this.acc = new Float32Array(MAXH * this.H2); this.psq = new Float32Array(MAXH * 2); }
      else this.acc = null;
      this.ecKey = new Int32Array(EVAL_MASK + 1); this.ecLo = new Int32Array(EVAL_MASK + 1); this.ecVal = new Int16Array(EVAL_MASK + 1);
    }
    load(board, stm, hm) {
      this.b.set(board); this.stm = stm; this.hm = hm; this.sp = 0;
      this.cnt.fill(0); this.hLo = 0; this.hHi = 0;
      for (let s = 0; s < NSQ; s++) {
        const p = this.b[s];
        if (!p) continue;
        this.cnt[p + 6]++;
        this.hLo ^= ZLO[(p + 6) * NSQ + s]; this.hHi ^= ZHI[(p + 6) * NSQ + s];
        if (p === KING) this.ksq[0] = s; else if (p === -KING) this.ksq[1] = s;
      }
      if (stm === -1) { this.hLo ^= SIDE_LO; this.hHi ^= SIDE_HI; }
      this.refreshAcc();
    }
    refreshAcc() {
      if (!this.nn) return;
      const H = this.nn.H, off = this.sp * this.H2, acc = this.acc, w1 = this.nn.w1;
      for (let c = 0; c < 2; c++) {
        const o = off + c * H;
        let ps = 0;
        for (let i = 0; i < H; i++) acc[o + i] = this.nn.b1[i];
        for (let s = 0; s < NSQ; s++) {
          const p = this.b[s];
          if (!p) continue;
          const fi = featIdx(c, p, s), wb = fi * H;
          ps += this.nn.p1[fi];
          for (let i = 0; i < H; i++) acc[o + i] += w1[wb + i];
        }
        this.psq[this.sp * 2 + c] = ps;
      }
    }
    /* set up from a start FEN plus a list of UCI moves (keeps the history for repetition checks) */
    setup(fen, moves = []) {
      const p = M.Pos.fromFen(fen);
      this.load(p.board, p.turn, p.halfmove);
      for (const u of moves) {
        const m = parseUci(u);
        if (!this.make(m)) { this.unmake(); throw new Error('illegal move ' + u); }
      }
      // forget nothing: history stays in histLo/histHi; reset the base so search plies index from here
    }
    attacked(sq, by) {
      const b = this.b;
      for (const s of PATT[by === 1 ? 0 : 1][sq]) if (b[s] === by * PAWN) return true;
      for (const s of KNT[sq]) if (b[s] === by * KNIGHT) return true;
      for (const s of KGT[sq]) if (b[s] === by * KING) return true;
      const q = by * QUEEN, rk = by * ROOK, bi = by * BISHOP;
      for (const ray of RR[sq]) for (const s of ray) { const p = b[s]; if (p) { if (p === rk || p === q) return true; break; } }
      for (const ray of BR[sq]) for (const s of ray) { const p = b[s]; if (p) { if (p === bi || p === q) return true; break; } }
      return false;
    }
    inCheck() { return this.attacked(this.ksq[this.stm === 1 ? 0 : 1], -this.stm); }
    /* pseudo-legal moves into list from index n; returns new end. noisyOnly: captures + promotions */
    gen(list, n, noisyOnly) {
      const b = this.b, t = this.stm, last = t === 1 ? S - 1 : 0, step = S * t;
      for (let sq = 0; sq < NSQ; sq++) {
        const p = b[sq] * t;
        if (p <= 0) continue;
        if (p === PAWN) {
          const to = sq + step, f = sq % S;
          if (to < 0 || to >= NSQ) continue;
          const promo = ((to / S) | 0) === last;
          if (b[to] === 0 && (promo || !noisyOnly)) {
            if (promo) { list[n++] = sq | (to << 6) | (QUEEN << 12); list[n++] = sq | (to << 6) | (KNIGHT << 12); list[n++] = sq | (to << 6) | (BISHOP << 12); }
            else list[n++] = sq | (to << 6);
          }
          if (f > 0 && b[to - 1] * t < 0) {
            const c = to - 1;
            if (promo) { list[n++] = sq | (c << 6) | (QUEEN << 12); list[n++] = sq | (c << 6) | (KNIGHT << 12); list[n++] = sq | (c << 6) | (BISHOP << 12); }
            else list[n++] = sq | (c << 6);
          }
          if (f < S - 1 && b[to + 1] * t < 0) {
            const c = to + 1;
            if (promo) { list[n++] = sq | (c << 6) | (QUEEN << 12); list[n++] = sq | (c << 6) | (KNIGHT << 12); list[n++] = sq | (c << 6) | (BISHOP << 12); }
            else list[n++] = sq | (c << 6);
          }
        } else if (p === KNIGHT || p === KING) {
          const tg = p === KNIGHT ? KNT[sq] : KGT[sq];
          for (let i = 0; i < tg.length; i++) { const to = tg[i], q = b[to] * t; if (q < 0 || (q === 0 && !noisyOnly)) list[n++] = sq | (to << 6); }
        } else {
          const rays = p === BISHOP ? BR[sq] : p === ROOK ? RR[sq] : RAYS[sq];
          for (let r = 0; r < rays.length; r++) {
            const ray = rays[r];
            for (let i = 0; i < ray.length; i++) {
              const to = ray[i], q = b[to] * t;
              if (q > 0) break;
              if (q < 0) { list[n++] = sq | (to << 6); break; }
              if (!noisyOnly) list[n++] = sq | (to << 6);
            }
          }
        }
      }
      return n;
    }
    _accMove(piece, from, to, newPiece, cap) {
      // accumulator sp+1 = accumulator sp + changed features (copy and update fused in one pass)
      const H = this.nn.H, H2 = this.H2, acc = this.acc, w1 = this.nn.w1;
      const src = this.sp * H2, dst = src + H2;
      const p1 = this.nn.p1, psq = this.psq, ps = this.sp * 2;
      for (let c = 0; c < 2; c++) {
        const o = dst + c * H, so = src + c * H;
        const fa = featIdx(c, piece, from), fb = featIdx(c, newPiece, to);
        const a = fa * H, bb = fb * H;
        if (cap) {
          const fk = featIdx(c, cap, to), k = fk * H;
          for (let i = 0; i < H; i++) acc[o + i] = acc[so + i] + w1[bb + i] - w1[a + i] - w1[k + i];
          psq[ps + 2 + c] = psq[ps + c] + p1[fb] - p1[fa] - p1[fk];
        } else {
          for (let i = 0; i < H; i++) acc[o + i] = acc[so + i] + w1[bb + i] - w1[a + i];
          psq[ps + 2 + c] = psq[ps + c] + p1[fb] - p1[fa];
        }
      }
    }
    /* make a pseudo-legal move; returns false if it leaves the mover in check (caller must still unmake) */
    make(m) {
      const b = this.b, f = m & 63, t = (m >> 6) & 63, pr = m >> 12, p = b[f], cap = b[t], sp = this.sp, stm = this.stm;
      this.histLo[sp] = this.hLo; this.histHi[sp] = this.hHi; this.mvStack[sp] = m;
      this.capStack[sp] = cap; this.pcStack[sp] = p; this.hmStack[sp] = this.hm;
      const np = pr ? pr * stm : p;
      if (this.nn) this._accMove(p, f, t, np, cap);
      let lo = this.hLo ^ ZLO[(p + 6) * NSQ + f] ^ ZLO[(np + 6) * NSQ + t] ^ SIDE_LO;
      let hi = this.hHi ^ ZHI[(p + 6) * NSQ + f] ^ ZHI[(np + 6) * NSQ + t] ^ SIDE_HI;
      if (cap) { lo ^= ZLO[(cap + 6) * NSQ + t]; hi ^= ZHI[(cap + 6) * NSQ + t]; this.cnt[cap + 6]--; }
      if (pr) { this.cnt[p + 6]--; this.cnt[np + 6]++; }
      this.hLo = lo; this.hHi = hi;
      b[t] = np; b[f] = 0;
      if (p === KING) this.ksq[0] = t; else if (p === -KING) this.ksq[1] = t;
      this.hm = cap || p === PAWN || p === -PAWN ? 0 : this.hm + 1;
      this.sp = sp + 1; this.stm = -stm;
      return !this.attacked(this.ksq[stm === 1 ? 0 : 1], -stm);
    }
    unmake() {
      const sp = --this.sp, m = this.mvStack[sp], f = m & 63, t = (m >> 6) & 63, p = this.pcStack[sp], cap = this.capStack[sp];
      this.stm = -this.stm;
      if (m >> 12) { this.cnt[this.b[t] + 6]--; this.cnt[p + 6]++; }
      if (cap) this.cnt[cap + 6]++;
      this.b[f] = p; this.b[t] = cap;
      if (p === KING) this.ksq[0] = f; else if (p === -KING) this.ksq[1] = f;
      this.hm = this.hmStack[sp]; this.hLo = this.histLo[sp]; this.hHi = this.histHi[sp];
    }
    makeNull() {
      const sp = this.sp;
      this.histLo[sp] = this.hLo; this.histHi[sp] = this.hHi; this.mvStack[sp] = 0; this.hmStack[sp] = this.hm;
      if (this.nn) { this.acc.copyWithin((sp + 1) * this.H2, sp * this.H2, (sp + 1) * this.H2); this.psq[sp * 2 + 2] = this.psq[sp * 2]; this.psq[sp * 2 + 3] = this.psq[sp * 2 + 1]; }
      this.hLo ^= SIDE_LO; this.hHi ^= SIDE_HI; this.stm = -this.stm; this.sp = sp + 1; this.hm = 0;
    }
    unmakeNull() {
      const sp = --this.sp;
      this.stm = -this.stm; this.hm = this.hmStack[sp]; this.hLo = this.histLo[sp]; this.hHi = this.histHi[sp];
    }
    isRepetition() {
      const lim = Math.max(0, this.sp - this.hm);
      for (let i = this.sp - 2; i >= lim; i -= 2) if (this.histLo[i] === this.hLo && this.histHi[i] === this.hHi) return true;
      return false;
    }
    repetitionCount() {
      let c = 1; const lim = Math.max(0, this.sp - this.hm);
      for (let i = this.sp - 2; i >= lim; i -= 2) if (this.histLo[i] === this.hLo && this.histHi[i] === this.hHi) c++;
      return c;
    }
    insufficient() {
      const c = this.cnt;
      if (c[7] || c[5] || c[11] || c[1] || c[10] || c[2]) return false; // pawns, queens, rooks
      return c[8] + c[9] + c[4] + c[3] <= 1;
    }
    hasPieces(side) {
      const c = this.cnt, o = 6;
      return side === 1 ? (c[o + 2] + c[o + 3] + c[o + 4] + c[o + 5]) > 0 : (c[o - 2] + c[o - 3] + c[o - 4] + c[o - 5]) > 0;
    }
    evaluate() {
      if (!this.nn) return hce(this);
      const i = this.hLo & EVAL_MASK;
      if (this.ecKey[i] === this.hHi && this.ecLo[i] === this.hLo) return this.ecVal[i];
      const v = Math.max(-MATE_BOUND + 1, Math.min(MATE_BOUND - 1, Math.round(this.nn.evaluate(this.acc, this.sp * this.H2, this.stm, this.psq[this.sp * 2], this.psq[this.sp * 2 + 1]))));
      this.ecKey[i] = this.hHi; this.ecLo[i] = this.hLo; this.ecVal[i] = v;
      return v;
    }
  }

  /* ---------------- hand-crafted evaluation ---------------- */
  function hce(bd) {
    const b = bd.b;
    let mg = 0, eg = 0, phase = 0;
    const pawnsW = new Int8Array(S), pawnsB = new Int8Array(S); // most advanced... use bitmask by file of ranks
    let bishW = 0, bishB = 0;
    for (let s = 0; s < NSQ; s++) {
      const p = b[s];
      if (p === PAWN) pawnsW[s % S] |= 1 << ((s / S) | 0);
      else if (p === -PAWN) pawnsB[s % S] |= 1 << ((s / S) | 0);
    }
    for (let s = 0; s < NSQ; s++) {
      const p = b[s];
      if (!p) continue;
      const a = p > 0 ? p : -p, sg = p > 0 ? 1 : -1, ws = p > 0 ? s : FLIP[s];
      phase += PHASE[a];
      let m = VMG[a] + PST_MG[a][ws], e = VEG[a] + PST_EG[a][ws];
      if (a === PAWN) {
        const f = s % S, r = (s / S) | 0, rr = p > 0 ? r : S - 1 - r;
        const enemy = p > 0 ? pawnsB : pawnsW, own = p > 0 ? pawnsW : pawnsB;
        // passed: no enemy pawn ahead on this or adjacent files
        const aheadMask = p > 0 ? (0x3f & ~((2 << r) - 1)) : ((1 << r) - 1);
        let blocked = (enemy[f] & aheadMask) !== 0;
        if (f > 0 && (enemy[f - 1] & aheadMask)) blocked = true;
        if (f < S - 1 && (enemy[f + 1] & aheadMask)) blocked = true;
        if (!blocked) {
          m += PASSED_MG[rr]; e += PASSED_EG[rr];
          const front = s + S * sg;
          if (front >= 0 && front < NSQ && b[front]) { m -= PASSED_MG[rr] >> 1; e -= PASSED_EG[rr] >> 1; }
        }
        if ((own[f] & ~(1 << r)) !== 0) { m -= 10; e -= 15; }               // doubled
        const iso = (f === 0 || !own[f - 1]) && (f === S - 1 || !own[f + 1]);
        if (iso) { m -= 8; e -= 10; }
      } else if (a === BISHOP) { if (p > 0) bishW++; else bishB++; }
      if (a === KNIGHT || a === BISHOP || a === QUEEN) {   // mobility
        let mob = 0;
        if (a === KNIGHT) { for (const t of KNT[s]) if (b[t] * sg <= 0) mob++; }
        else {
          const rays = a === BISHOP ? BR[s] : RAYS[s];
          for (const ray of rays) for (const t of ray) { const q = b[t] * sg; if (q > 0) break; mob++; if (q < 0) break; }
        }
        const k = a === QUEEN ? 2 : 4;
        m += k * (mob - 3); e += k * (mob - 3);
      }
      mg += sg * m; eg += sg * e;
    }
    if (bishW >= 2) { mg += 25; eg += 35; }
    if (bishB >= 2) { mg -= 25; eg -= 35; }
    const ph = Math.min(phase, PHASE_MAX);
    const sc = (mg * ph + eg * (PHASE_MAX - ph)) / PHASE_MAX;
    return Math.round(sc) * bd.stm + 8;
  }

  function parseUci(u) {
    const promo = u.length > 4 ? { q: QUEEN, r: ROOK, b: BISHOP, n: KNIGHT }[u[4]] : 0;
    return M.parseSq(u.slice(0, 2)) | (M.parseSq(u.slice(2, 4)) << 6) | (promo << 12);
  }

  /* ---------------- search ---------------- */
  const LMR = [];
  for (let d = 0; d < 64; d++) { LMR.push(new Int8Array(64)); for (let m = 0; m < 64; m++) LMR[d][m] = d && m ? Math.floor(0.6 + Math.log(d) * Math.log(m) / 2.2) : 0; }

  class Search {
    constructor(board, ttBits = 20) {
      this.bd = board;
      const N = 1 << ttBits;
      this.ttMask = N - 1; this.ttKey = new Int32Array(N); this.ttMove = new Int32Array(N);
      this.ttScore = new Int16Array(N); this.ttDepth = new Int8Array(N); this.ttFlag = new Int8Array(N);
      this.list = new Int32Array(MAXPLY * 192); this.score = new Int32Array(MAXPLY * 192);
      this.killers = new Int32Array(MAXPLY * 2); this.hist = new Int32Array(2 * 64 * 64);
      this.pv = new Int32Array(MAXPLY * MAXPLY); this.pvLen = new Int32Array(MAXPLY);
      this.nodes = 0; this.stop = false; this.excluded = 0;
    }
    clear() { this.ttKey.fill(0); this.ttMove.fill(0); this.ttDepth.fill(0); this.hist.fill(0); this.killers.fill(0); }
    checkLimits() {
      if (this.depthDone < 1) return;
      if ((this.maxNodes && this.nodes >= this.maxNodes) || (this.deadline && Date.now() >= this.deadline) || (this.shouldStop && this.shouldStop())) this.stop = true;
    }
    orderMoves(start, end, ply, ttMove) {
      const bd = this.bd, b = bd.b, L = this.list, SC = this.score, side = bd.stm === 1 ? 0 : 1;
      const k1 = this.killers[ply * 2], k2 = this.killers[ply * 2 + 1];
      for (let i = start; i < end; i++) {
        const m = L[i];
        let s;
        if (m === ttMove) s = 2000000;
        else {
          const cap = b[(m >> 6) & 63], pr = m >> 12;
          if (cap) s = 1000000 + VAL[cap < 0 ? -cap : cap] * 16 - VAL[Math.abs(b[m & 63])] / 16;
          else if (pr === QUEEN) s = 950000;
          else if (pr) s = -100000;
          else if (m === k1) s = 900000;
          else if (m === k2) s = 899000;
          else s = this.hist[side * 4096 + (m & 4095)];
        }
        SC[i] = s;
      }
    }
    pick(i, end) {
      const L = this.list, SC = this.score;
      let bi = i, bs = SC[i];
      for (let j = i + 1; j < end; j++) if (SC[j] > bs) { bs = SC[j]; bi = j; }
      if (bi !== i) { const t = L[i]; L[i] = L[bi]; L[bi] = t; const u = SC[i]; SC[i] = SC[bi]; SC[bi] = u; }
      return L[i];
    }
    qsearch(alpha, beta, ply) {
      if ((++this.nodes & 1023) === 0) this.checkLimits();
      if (this.stop) return 0;
      const bd = this.bd;
      if (ply >= MAXPLY - 1) return bd.evaluate();
      if (bd.insufficient()) return 0;
      const inCheck = bd.inCheck();
      let best = -INF, stand = -INF;
      if (!inCheck) {
        stand = bd.evaluate();
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
        best = stand;
      }
      const start = ply * 192, end = bd.gen(this.list, start, !inCheck);
      this.orderMoves(start, end, ply, 0);
      let legal = 0;
      for (let i = start; i < end; i++) {
        const m = this.pick(i, end);
        if (!inCheck) {
          const cap = bd.b[(m >> 6) & 63];
          if ((m >> 12) && (m >> 12) !== QUEEN) continue;   // under-promotions are not worth it here
          if (cap && !(m >> 12) && stand + VAL[cap < 0 ? -cap : cap] + 180 < alpha) continue; // delta pruning
        }
        const ok = bd.make(m);
        if (!ok) { bd.unmake(); continue; }
        legal++;
        const sc = -this.qsearch(-beta, -alpha, ply + 1);
        bd.unmake();
        if (this.stop) return 0;
        if (sc > best) { best = sc; if (sc > alpha) { alpha = sc; if (sc >= beta) break; } }
      }
      if (inCheck && legal === 0) return -MATE + ply;
      return best;
    }
    negamax(depth, alpha, beta, ply, doNull) {
      if ((++this.nodes & 1023) === 0) this.checkLimits();
      if (this.stop) return 0;
      const bd = this.bd, pvNode = beta - alpha > 1;
      this.pvLen[ply] = ply;
      if (ply > 0) {
        if (bd.hm >= 100 || bd.isRepetition() || bd.insufficient()) return 0;
        if (alpha < -MATE + ply) alpha = -MATE + ply;
        if (beta > MATE - ply - 1) beta = MATE - ply - 1;
        if (alpha >= beta) return alpha;
      }
      const inCheck = bd.inCheck();
      if (inCheck) depth++;
      if (depth <= 0) return this.qsearch(alpha, beta, ply);
      if (ply >= MAXPLY - 2) return bd.evaluate();
      // transposition table
      const ti = bd.hLo & this.ttMask;
      let ttMove = 0;
      if (this.ttKey[ti] === bd.hHi && this.ttDepth[ti] > 0) {
        ttMove = this.ttMove[ti];
        if (!pvNode && ply > 0 && this.ttDepth[ti] >= depth) {
          let sc = this.ttScore[ti];
          if (sc > MATE_BOUND) sc -= ply; else if (sc < -MATE_BOUND) sc += ply;
          const fl = this.ttFlag[ti];
          if (fl === EXACT || (fl === LOWER && sc >= beta) || (fl === UPPER && sc <= alpha)) return sc;
        }
      }
      const ev = inCheck || pvNode ? -INF : bd.evaluate();
      if (!pvNode && !inCheck && Math.abs(beta) < MATE_BOUND) {
        if (depth <= 4 && ev - 85 * depth >= beta) return ev;                       // reverse futility
        if (doNull && depth >= 3 && ev >= beta && bd.hasPieces(bd.stm)) {          // null move
          const R = 2 + (depth >> 2) + (ev - beta > 200 ? 1 : 0);
          bd.makeNull();
          const sc = -this.negamax(depth - 1 - R, -beta, -beta + 1, ply + 1, false);
          bd.unmakeNull();
          if (this.stop) return 0;
          if (sc >= beta) return sc >= MATE_BOUND ? beta : sc;
        }
      }
      const start = ply * 192, end = bd.gen(this.list, start, false);
      this.orderMoves(start, end, ply, ttMove);
      const side = bd.stm === 1 ? 0 : 1, k1 = this.killers[ply * 2], k2 = this.killers[ply * 2 + 1];
      let best = -INF, bestMove = 0, legal = 0;
      const origAlpha = alpha;
      for (let i = start; i < end; i++) {
        const m = this.pick(i, end);
        if (ply === 0 && m === this.excluded) continue;
        const quiet = bd.b[(m >> 6) & 63] === 0 && !(m >> 12);
        if (!bd.make(m)) { bd.unmake(); continue; }
        legal++;
        const givesCheck = bd.inCheck();
        if (!pvNode && !inCheck && quiet && !givesCheck && legal > 1 && best > -MATE_BOUND) {
          if (depth <= 2 && ev + 110 * depth <= alpha) { bd.unmake(); continue; }   // futility
          if (depth <= 3 && legal > 3 + 3 * depth * depth) { bd.unmake(); continue; } // late move pruning
        }
        let sc;
        if (legal === 1) sc = -this.negamax(depth - 1, -beta, -alpha, ply + 1, true);
        else {
          let r = 0;
          if (depth >= 3 && quiet && !inCheck && !givesCheck && legal > 2) {
            r = LMR[Math.min(depth, 63)][Math.min(legal, 63)];
            if (pvNode) r--;
            if (m === k1 || m === k2) r--;
            if (r < 0) r = 0; if (r > depth - 2) r = depth - 2;
          }
          sc = -this.negamax(depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
          if (sc > alpha && r > 0) sc = -this.negamax(depth - 1, -alpha - 1, -alpha, ply + 1, true);
          if (sc > alpha && sc < beta) sc = -this.negamax(depth - 1, -beta, -alpha, ply + 1, true);
        }
        bd.unmake();
        if (this.stop) return 0;
        if (sc > best) {
          best = sc; bestMove = m;
          if (sc > alpha) {
            alpha = sc;
            const P = this.pv, base = ply * MAXPLY, nb = (ply + 1) * MAXPLY;
            P[base + ply] = m;
            for (let j = ply + 1; j < this.pvLen[ply + 1]; j++) P[base + j] = P[nb + j];
            this.pvLen[ply] = Math.max(ply + 1, this.pvLen[ply + 1]);
            if (alpha >= beta) {
              if (quiet) {
                if (m !== k1) { this.killers[ply * 2 + 1] = k1; this.killers[ply * 2] = m; }
                const hi = side * 4096 + (m & 4095);
                this.hist[hi] += depth * depth;
                if (this.hist[hi] > 800000) for (let j = 0; j < this.hist.length; j++) this.hist[j] >>= 1;
              }
              break;
            }
          }
        }
      }
      if (legal === 0) return inCheck ? -MATE + ply : 0;
      let st = best;
      if (st > MATE_BOUND) st += ply; else if (st < -MATE_BOUND) st -= ply;
      if (!(ply === 0 && this.excluded) && (this.ttDepth[ti] <= depth || this.ttKey[ti] !== bd.hHi)) {
        this.ttKey[ti] = bd.hHi; this.ttMove[ti] = bestMove; this.ttScore[ti] = st; this.ttDepth[ti] = Math.min(depth, 127);
        this.ttFlag[ti] = best >= beta ? LOWER : best > origAlpha ? EXACT : UPPER;
      }
      return best;
    }
    rootMoves() {
      const bd = this.bd, out = [], tmp = new Int32Array(192), n = bd.gen(tmp, 0, false);
      for (let i = 0; i < n; i++) { if (bd.make(tmp[i])) out.push(tmp[i]); bd.unmake(); }
      return out;
    }
    /* opts: {timeMs (fixed), avgMs (adaptive), maxDepth, maxNodes, onIter(info), shouldStop()}
       -> {move, score, depth, pv, nodes, ms}
       avgMs: Stockfish-style time management. Think for about avgMs, longer while the best move keeps
       changing or the score is falling, shorter once both have settled; never more than 4 x avgMs. */
    think(opts = {}) {
      const bd = this.bd, t0 = Date.now(), avg = opts.avgMs || 0;
      this.nodes = 0; this.stop = false; this.depthDone = 0;
      this.maxNodes = opts.maxNodes || 0; this.shouldStop = opts.shouldStop || null;
      this.deadline = avg ? t0 + 4 * avg : opts.timeMs ? t0 + opts.timeMs : 0;
      let changes = 0, lastBest = 0, stable = 0;
      const scores = [];
      const maxDepth = Math.min(opts.maxDepth || 64, MAXPLY - 10);
      this.excluded = opts.exclude || 0;
      const legal = this.rootMoves().filter(m => m !== this.excluded);
      if (!legal.length && this.excluded) { this.excluded = 0; return null; }
      if (!legal.length) return { move: 0, score: bd.inCheck() ? -MATE : 0, depth: 0, pv: [], nodes: 0, ms: 0 };
      let result = { move: legal[0], score: 0, depth: 0, pv: [legal[0]], nodes: 0, ms: 0 };
      let prev = 0;
      for (let d = 1; d <= maxDepth; d++) {
        let lo = -INF, hi = INF, delta = 30, sc;
        if (d >= 4) { lo = Math.max(-INF, prev - delta); hi = Math.min(INF, prev + delta); }
        for (;;) {
          sc = this.negamax(d, lo, hi, 0, false);
          if (this.stop) break;
          if (sc <= lo && lo > -INF) { lo = Math.max(-INF, sc - delta); delta *= 2; }
          else if (sc >= hi && hi < INF) { hi = Math.min(INF, sc + delta); delta *= 2; }
          else break;
          if (delta > 600) { lo = -INF; hi = INF; }
        }
        if (this.stop) break;
        prev = sc;
        const pv = Array.from(this.pv.subarray(0, this.pvLen[0]));
        result = { move: pv[0] || legal[0], score: sc, depth: d, pv, nodes: this.nodes, ms: Date.now() - t0 };
        this.depthDone = d;
        if (opts.onIter) opts.onIter(result);
        if (legal.length === 1 && d >= 4) break;
        if (Math.abs(sc) > MATE_BOUND && d > (MATE - Math.abs(sc)) + 3) break;
        if (avg) {
          if (result.move !== lastBest && lastBest) changes += 1;
          stable = result.move === lastBest ? stable + 1 : 0;
          lastBest = result.move; scores.push(sc); changes *= 0.6;
          if (d >= 5) {
            const prev3 = scores.slice(-4, -1), prevAvg = prev3.length ? prev3.reduce((x, y) => x + y, 0) / prev3.length : sc;
            const falling = Math.min(1.6, Math.max(0.6, (100 + 8 * (prevAvg - sc)) / 100));
            const instability = 1 + 1.8 * changes;
            const stability = stable >= 6 ? 0.55 : stable >= 4 ? 0.7 : stable >= 2 ? 0.85 : 1.15;
            const total = Math.min(avg * falling * instability * stability, avg * 4 * 0.9);
            if (Date.now() - t0 > total * 0.55) break;
          }
        } else if (this.deadline && Date.now() - t0 > (this.deadline - t0) * 0.5) break;
        if (this.maxNodes && this.nodes > this.maxNodes * 0.5) break;
      }
      result.nodes = this.nodes; result.ms = Date.now() - t0;
      this.excluded = 0;
      return result;
    }
  }

  function perft(bd, d) {
    if (d === 0) return 1;
    const list = new Int32Array(192), n = bd.gen(list, 0, false);
    let c = 0;
    for (let i = 0; i < n; i++) { if (bd.make(list[i])) c += perft(bd, d - 1); bd.unmake(); }
    return c;
  }
  const scoreText = (sc) => Math.abs(sc) > MATE_BOUND ? (sc > 0 ? '#' : '#-') + Math.ceil((MATE - Math.abs(sc)) / 2) : (sc / 100).toFixed(2);

  return { Board, Search, NNUE, hce, perft, parseUci, featIdx, scoreText, MATE, MATE_BOUND, NFEAT, FLIP };
})();
if (typeof module !== 'undefined') module.exports = SF;

/* ---------------- worker protocol ----------------
   in:  {type:'nnue', json}  (json null = hand-crafted eval)            -> {type:'ready', params}
        {type:'think', id, fen, moves:[uci], timeMs | avgMs, maxDepth}
             -> {type:'iter', id, info} for every finished depth, then {type:'result', id, info}
   Stop early by terminating the worker.                                                       */
if (typeof self !== 'undefined' && typeof window === 'undefined' && typeof importScripts === 'function') {
  let nnue = null, board = null, search = null;
  const pack = (info, bd, startFen, moves) => {
    // convert the PV to SAN with the rules engine
    let p = MC.Pos.fromFen(startFen);
    for (const u of moves) p = p.make(p.legal().find(m => MC.uci(m) === u));
    const san = [], uci = [];
    for (const m of info.pv) {
      if (!p.legal().includes(m)) break;
      san.push(p.san(m)); uci.push(MC.uci(m)); p = p.make(m);
    }
    return { depth: info.depth, score: info.score, nodes: info.nodes, ms: info.ms, pv: uci, san, move: info.move ? MC.uci(info.move) : null };
  };
  self.onmessage = e => {
    const msg = e.data;
    try {
      if (msg.type === 'nnue') {
        nnue = msg.json ? new SF.NNUE(msg.json) : null;
        board = new SF.Board(nnue); search = new SF.Search(board, 20);
        self.postMessage({ type: 'ready', params: nnue ? nnue.params : 0 });
      } else if (msg.type === 'analyse') {
        // move review: best move & score before the move, score of the played move, second-best score
        // (to recognise "only moves") and whether the move sacrifices material along the engine's line
        const T = msg.timeMs || 350, V = [0, 100, 310, 320, 500, 900, 0];
        board.setup(msg.fen, msg.moves);
        const mover = board.stm, legal = search.rootMoves(), played = SF.parseUci(msg.played);
        const material = () => { let s = 0; for (let i = 0; i < 36; i++) { const p = board.b[i]; s += p > 0 ? V[p] : -V[-p]; } return s * mover; };
        const r1 = search.think({ timeMs: T });
        let second = null, playedScore, pvAfter;
        if (legal.length > 1 && r1.move === played) { const r2 = search.think({ timeMs: T * 0.6, exclude: played }); second = r2 ? r2.score : null; }
        if (r1.move === played) { playedScore = r1.score; pvAfter = r1.pv.slice(1); }
        else { board.make(played); const r3 = search.think({ timeMs: T }); playedScore = -r3.score; pvAfter = r3.pv; board.unmake(); }
        // sacrifice: material (mover's view) at the last quiet point within 6 plies of the line after the move
        const m0 = material();
        let made = 0, matEnd;
        board.make(played); made++; matEnd = material();
        for (let k = 0; k < Math.min(6, pvAfter.length); k++) {
          if (!board.make(pvAfter[k])) { board.unmake(); break; }
          made++;
          const nxt = pvAfter[k + 1];
          if (k >= 1 && (nxt === undefined || board.b[(nxt >> 6) & 63] === 0)) { matEnd = material(); if (k >= 3) break; }
        }
        while (made--) board.unmake();
        const toSan = m => { let p = MC.Pos.fromFen(msg.fen); for (const u of msg.moves) p = p.make(p.legal().find(x => MC.uci(x) === u)); return p.san(m); };
        self.postMessage({ type: 'analysis', id: msg.id, legalCount: legal.length, best: MC.uci(r1.move), bestSan: toSan(r1.move),
          bestScore: r1.score, second, playedScore, sacrifice: m0 - matEnd >= 200, mover });
      } else if (msg.type === 'think') {
        board.setup(msg.fen, msg.moves);
        const info = search.think({ timeMs: msg.timeMs, avgMs: msg.avgMs, maxDepth: msg.maxDepth,
          onIter: it => self.postMessage({ type: 'iter', id: msg.id, info: pack(it, board, msg.fen, msg.moves) }) });
        self.postMessage({ type: 'result', id: msg.id, info: pack(info, board, msg.fen, msg.moves) });
      }
    } catch (err) {
      self.postMessage({ type: 'error', id: msg.id, message: String(err && err.message || err) });
    }
  };
}
