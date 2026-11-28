"""A small classical engine (material + piece-square tables, alpha-beta with
quiescence search). Used as a benchmark opponent and as the optional teacher
for bootstrapping the network before self-play."""
import math
import random

from .game import (SIZE, NSQ, WHITE, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING,
                   move_to, move_from, move_promo)

VALUE = [0, 100, 300, 320, 500, 900, 0]
MATE = 100000


def _center_bonus(sq, scale):
    f, r = sq % SIZE, sq // SIZE
    d = abs(f - 2.5) + abs(r - 2.5)  # 1 (centre) .. 5 (corner)
    return int(scale * (3 - d))


# piece-square tables from White's point of view
PST = [[0] * NSQ for _ in range(7)]
for _s in range(NSQ):
    _r = _s // SIZE
    PST[PAWN][_s] = [0, 0, 8, 18, 45, 0][_r] + _center_bonus(_s, 2)
    PST[KNIGHT][_s] = _center_bonus(_s, 10)
    PST[BISHOP][_s] = _center_bonus(_s, 5)
    PST[ROOK][_s] = _center_bonus(_s, 2)
    PST[QUEEN][_s] = _center_bonus(_s, 3)
KING_MID = [(-30 if _s // SIZE >= 2 else 0) for _s in range(NSQ)]
KING_END = [_center_bonus(_s, 8) for _s in range(NSQ)]
FLIP = [(SIZE - 1 - s // SIZE) * SIZE + s % SIZE for s in range(NSQ)]


def evaluate(pos):
    """Static evaluation in centipawns from the side to move's view."""
    b = pos.board
    score = 0
    queens = 0
    kings = []
    for s in range(NSQ):
        p = b[s]
        if not p:
            continue
        a = p if p > 0 else -p
        if a == KING:
            kings.append((p, s))
            continue
        if a == QUEEN:
            queens += 1
        ps = s if p > 0 else FLIP[s]
        v = VALUE[a] + PST[a][ps]
        score += v if p > 0 else -v
    table = KING_MID if queens else KING_END
    for p, s in kings:
        score += table[s] if p > 0 else -table[FLIP[s]]
    return score if pos.turn == WHITE else -score


def _mvv_lva(pos, m):
    b = pos.board
    victim = abs(b[move_to(m)])
    if victim == 0 and abs(b[move_from(m)]) == PAWN and (move_to(m) - move_from(m)) % SIZE:
        victim = PAWN  # en passant
    return VALUE[victim] * 10 - VALUE[abs(b[move_from(m)])] + (VALUE[move_promo(m)] if move_promo(m) else 0)


def _is_noisy(pos, m):
    b = pos.board
    if b[move_to(m)] != 0 or move_promo(m) == QUEEN:
        return True
    return abs(b[move_from(m)]) == PAWN and (move_to(m) - move_from(m)) % SIZE != 0


class Searcher:
    def __init__(self):
        self.nodes = 0

    def qsearch(self, pos, alpha, beta, qdepth=0):
        self.nodes += 1
        moves = pos.legal_moves()
        if not moves:
            return -MATE if pos.in_check() else 0
        stand = evaluate(pos)
        if stand >= beta or qdepth > 6:
            return stand
        if stand > alpha:
            alpha = stand
        noisy = [m for m in moves if _is_noisy(pos, m)]
        noisy.sort(key=lambda m: -_mvv_lva(pos, m))
        for m in noisy:
            sc = -self.qsearch(pos.make(m), -beta, -alpha, qdepth + 1)
            if sc >= beta:
                return sc
            if sc > alpha:
                alpha = sc
        return alpha

    def negamax(self, pos, depth, alpha, beta, ply=0):
        out = pos.outcome()
        if out is not None:
            if out[0] == 0:
                return 0
            return -MATE + ply
        if depth <= 0:
            return self.qsearch(pos, alpha, beta)
        self.nodes += 1
        moves = sorted(pos.legal_moves(), key=lambda m: -_mvv_lva(pos, m) if _is_noisy(pos, m) else 0)
        best = -MATE - 1
        for m in moves:
            sc = -self.negamax(pos.make(m), depth - 1, -beta, -alpha, ply + 1)
            if sc > best:
                best = sc
            if sc > alpha:
                alpha = sc
            if alpha >= beta:
                break
        return best

    def score_moves(self, pos, depth=1):
        """Exact (full-window) score of every legal move, side to move's view."""
        return [-self.negamax(pos.make(m), depth - 1, -MATE - 1, MATE + 1, 1) for m in pos.legal_moves()]

    def best_move(self, pos, depth=2, rng=None):
        moves = pos.legal_moves()
        best, best_moves = -MATE - 2, []
        alpha = -MATE - 1
        order = sorted(moves, key=lambda m: -_mvv_lva(pos, m) if _is_noisy(pos, m) else 0)
        for m in order:
            sc = -self.negamax(pos.make(m), depth - 1, -MATE - 1, -alpha + 1, 1)
            if sc > best:
                best, best_moves = sc, [m]
            elif sc == best:
                best_moves.append(m)
            alpha = max(alpha, sc)
        r = rng or random
        return r.choice(best_moves), best


def softmax_policy(scores, temperature_cp):
    mx = max(scores)
    ex = [math.exp((s - mx) / temperature_cp) for s in scores]
    t = sum(ex)
    return [e / t for e in ex]
