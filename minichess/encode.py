"""Neural-network input planes and policy (action) encoding.

Everything is seen from the side to move: when Black is to move the board is
mirrored vertically and the colours swapped, so the network always "plays White".
This is exact because the start position and the rules (no castling) are
symmetric under that transform.

Input: NUM_PLANES x 6 x 6
   0-5   own   P N B R Q K
   6-11  enemy P N B R Q K
   12    en-passant target square
   13    this position has occurred before (repetition)
   14    half-move clock / 100 (fifty-move rule progress)
   15    constant 1 (lets convolutions see the board edge)

Policy: 57 move-type planes x 36 from-squares = 2052 actions (AlphaZero style)
   planes 0-39   queen-like moves: direction (8, order N NE E SE S SW W NW) x distance 1..5
   planes 40-47  knight moves
   planes 48-56  under-promotions: (capture-left, straight, capture-right) x (R, B, N)
   action index = plane * 36 + from_square (from the side-to-move's point of view)
"""
import numpy as np

from .game import (SIZE, NSQ, WHITE, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING,
                   DIRS, KNIGHT_DELTAS, move_from, move_to, move_promo)

NUM_PLANES = 16
NUM_MOVE_PLANES = 57
NUM_ACTIONS = NUM_MOVE_PLANES * NSQ
UNDERPROMO = {ROOK: 0, BISHOP: 1, KNIGHT: 2}

FLIP_SQ = [(SIZE - 1 - s // SIZE) * SIZE + s % SIZE for s in range(NSQ)]     # vertical mirror
MIRROR_SQ = [(s // SIZE) * SIZE + (SIZE - 1 - s % SIZE) for s in range(NSQ)]  # left-right mirror


def _sign(x):
    return (x > 0) - (x < 0)


def plane_of(df, dr, promo):
    """Move-type plane for a move with displacement (df, dr) in the mover's frame."""
    if promo in UNDERPROMO:
        return 48 + (df + 1) * 3 + UNDERPROMO[promo]
    if (df, dr) in KNIGHT_DELTAS:
        return 40 + KNIGHT_DELTAS.index((df, dr))
    d = DIRS.index((_sign(df), _sign(dr)))
    dist = max(abs(df), abs(dr))
    return d * 5 + dist - 1


_ACTION_CACHE = {}


def move_to_action(m, turn):
    key = m if turn == WHITE else -m - 1
    a = _ACTION_CACHE.get(key)
    if a is None:
        frm, to, promo = move_from(m), move_to(m), move_promo(m)
        if turn != WHITE:
            frm, to = FLIP_SQ[frm], FLIP_SQ[to]
        df = to % SIZE - frm % SIZE
        dr = to // SIZE - frm // SIZE
        a = plane_of(df, dr, promo) * NSQ + frm
        _ACTION_CACHE[key] = a
    return a


def _build_mirror_actions():
    """Permutation mapping an action to its left-right mirrored action (for augmentation)."""
    perm = np.arange(NUM_ACTIONS)
    for plane in range(NUM_MOVE_PLANES):
        if plane < 40:
            d, dist = divmod(plane, 5)
            df, dr = DIRS[d]
            mplane = DIRS.index((-df, dr)) * 5 + dist
        elif plane < 48:
            df, dr = KNIGHT_DELTAS[plane - 40]
            mplane = 40 + KNIGHT_DELTAS.index((-df, dr))
        else:
            k = plane - 48
            dfi, piece = divmod(k, 3)
            mplane = 48 + (2 - dfi) * 3 + piece
        for s in range(NSQ):
            perm[plane * NSQ + s] = mplane * NSQ + MIRROR_SQ[s]
    return perm


MIRROR_ACTION = _build_mirror_actions()


def encode_position(pos, out=None):
    """Return float32 array (NUM_PLANES, 6, 6) for ``pos`` from the side-to-move's view."""
    x = out if out is not None else np.zeros((NUM_PLANES, SIZE, SIZE), dtype=np.float32)
    if out is not None:
        x[:] = 0
    flat = x.reshape(NUM_PLANES, NSQ)
    turn = pos.turn
    b = pos.board
    flip = turn != WHITE
    for s in range(NSQ):
        p = b[s]
        if p:
            ps = FLIP_SQ[s] if flip else s
            if p * turn > 0:
                flat[abs(p) - 1, ps] = 1.0
            else:
                flat[5 + abs(p), ps] = 1.0
    if pos.ep >= 0:
        flat[12, FLIP_SQ[pos.ep] if flip else pos.ep] = 1.0
    if pos.halfmove >= 4 and pos.repetition_count() >= 2:
        flat[13, :] = 1.0
    flat[14, :] = min(pos.halfmove, 100) / 100.0
    flat[15, :] = 1.0
    return x


def mirror_planes(x):
    """Left-right mirror of encoded planes (..., 6, 6)."""
    return x[..., ::-1].copy()
