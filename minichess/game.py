"""Rules engine for MiniChess6: chess on a 6x6 board with both rooks removed.

Board layout
------------
Files a-f, ranks 1-6. Square index ``sq = rank * 6 + file`` (rank 0 is rank 1).

Start position (FEN-like, ranks 6 -> 1):
    nbqkbn/pppppp/6/6/PPPPPP/NBQKBN w - - 0 1

    6  n b q k b n
    5  p p p p p p
    4  . . . . . .
    3  . . . . . .
    2  P P P P P P
    1  N B Q K B N
       a b c d e f

Rules are ordinary chess except:
  * no castling (there are no rooks)
  * pawns only ever move one square forward (no double step, hence no en passant)
  * promotion on the last rank to queen, bishop or knight (not rook)
  * checkmate wins; stalemate, threefold repetition, the fifty-move rule and
    insufficient material are draws.
"""

SIZE = 6
NSQ = 36
EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = range(7)
WHITE, BLACK = 1, -1
PIECE_CHARS = '.PNBRQK'
PROMO_PIECES = (QUEEN, BISHOP, KNIGHT)
START_FEN = 'nbqkbn/pppppp/6/6/PPPPPP/NBQKBN w - - 0 1'

# Direction order matters: it defines the policy planes (see encode.py).
DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]  # N NE E SE S SW W NW
ROOK_DIR_IDX = (0, 2, 4, 6)
BISHOP_DIR_IDX = (1, 3, 5, 7)
KNIGHT_DELTAS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def sq_of(f, r):
    return r * SIZE + f


def on_board(f, r):
    return 0 <= f < SIZE and 0 <= r < SIZE


def sq_name(sq):
    return 'abcdef'[sq % SIZE] + str(sq // SIZE + 1)


def parse_sq(name):
    return sq_of('abcdef'.index(name[0]), int(name[1]) - 1)


# ---------------------------------------------------------------- tables
RAYS = [[[] for _ in range(8)] for _ in range(NSQ)]
KNIGHT_TARGETS = [[] for _ in range(NSQ)]
KING_TARGETS = [[] for _ in range(NSQ)]
# PAWN_ATTACKERS[c][sq]: squares from which a pawn of colour c attacks sq (c index 0=white,1=black)
PAWN_ATTACKERS = [[[] for _ in range(NSQ)] for _ in range(2)]
for _sq in range(NSQ):
    _f, _r = _sq % SIZE, _sq // SIZE
    for _d, (_df, _dr) in enumerate(DIRS):
        _x, _y = _f + _df, _r + _dr
        while on_board(_x, _y):
            RAYS[_sq][_d].append(sq_of(_x, _y))
            _x += _df
            _y += _dr
        if on_board(_f + _df, _r + _dr):
            KING_TARGETS[_sq].append(sq_of(_f + _df, _r + _dr))
    for _df, _dr in KNIGHT_DELTAS:
        if on_board(_f + _df, _r + _dr):
            KNIGHT_TARGETS[_sq].append(sq_of(_f + _df, _r + _dr))
    for _df in (-1, 1):
        if on_board(_f + _df, _r - 1):
            PAWN_ATTACKERS[0][_sq].append(sq_of(_f + _df, _r - 1))  # white pawn below
        if on_board(_f + _df, _r + 1):
            PAWN_ATTACKERS[1][_sq].append(sq_of(_f + _df, _r + 1))  # black pawn above
ROOK_RAYS = [[RAYS[s][d] for d in ROOK_DIR_IDX] for s in range(NSQ)]
BISHOP_RAYS = [[RAYS[s][d] for d in BISHOP_DIR_IDX] for s in range(NSQ)]
QUEEN_RAYS = [RAYS[s] for s in range(NSQ)]


# ---------------------------------------------------------------- moves
def make_move_int(frm, to, promo=0):
    return frm | (to << 6) | (promo << 12)


def move_from(m):
    return m & 63


def move_to(m):
    return (m >> 6) & 63


def move_promo(m):
    return m >> 12


def move_uci(m):
    s = sq_name(move_from(m)) + sq_name(move_to(m))
    if move_promo(m):
        s += PIECE_CHARS[move_promo(m)].lower()
    return s


def parse_uci(s):
    promo = 0
    if len(s) == 5:
        promo = PIECE_CHARS.index(s[4].upper())
    return make_move_int(parse_sq(s[0:2]), parse_sq(s[2:4]), promo)


def is_attacked(board, sq, by):
    """Is square ``sq`` attacked by colour ``by`` (WHITE=1 / BLACK=-1)?"""
    for s in PAWN_ATTACKERS[0 if by == WHITE else 1][sq]:
        if board[s] == by * PAWN:
            return True
    kn = by * KNIGHT
    for s in KNIGHT_TARGETS[sq]:
        if board[s] == kn:
            return True
    kg = by * KING
    for s in KING_TARGETS[sq]:
        if board[s] == kg:
            return True
    q = by * QUEEN
    r = by * ROOK
    for ray in ROOK_RAYS[sq]:
        for s in ray:
            p = board[s]
            if p:
                if p == r or p == q:
                    return True
                break
    b = by * BISHOP
    for ray in BISHOP_RAYS[sq]:
        for s in ray:
            p = board[s]
            if p:
                if p == b or p == q:
                    return True
                break
    return False


class Position:
    """Immutable-style game state. ``make`` returns a new Position linked to its parent
    (the parent chain is used for threefold-repetition detection)."""

    __slots__ = ('board', 'turn', 'ep', 'halfmove', 'fullmove', 'prev', 'key', '_legal', '_outcome')

    def __init__(self, board, turn, ep=-1, halfmove=0, fullmove=1, prev=None):
        self.board = board
        self.turn = turn
        self.ep = ep
        self.halfmove = halfmove
        self.fullmove = fullmove
        self.prev = prev
        self._legal = None
        self._outcome = False  # False = not computed yet
        self.key = (tuple(board), turn, ep if self._ep_relevant() else -1)

    # ------------------------------------------------------------ construction
    @classmethod
    def start(cls):
        return cls.from_fen(START_FEN)

    @classmethod
    def from_fen(cls, fen):
        parts = fen.split()
        rows = parts[0].split('/')
        assert len(rows) == SIZE, 'need 6 ranks'
        board = [0] * NSQ
        for i, row in enumerate(rows):
            r = SIZE - 1 - i
            f = 0
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                else:
                    t = PIECE_CHARS.index(ch.upper())
                    board[sq_of(f, r)] = t if ch.isupper() else -t
                    f += 1
            assert f == SIZE, 'bad rank in FEN: ' + row
        turn = WHITE if (len(parts) < 2 or parts[1] == 'w') else BLACK
        # parts[2] is the (always '-') castling field
        ep = -1  # no en passant in this variant
        halfmove = int(parts[4]) if len(parts) > 4 else 0
        fullmove = int(parts[5]) if len(parts) > 5 else 1
        return cls(board, turn, ep, halfmove, fullmove)

    def fen(self):
        rows = []
        for r in range(SIZE - 1, -1, -1):
            row, empty = '', 0
            for f in range(SIZE):
                p = self.board[sq_of(f, r)]
                if p == 0:
                    empty += 1
                    continue
                if empty:
                    row += str(empty)
                    empty = 0
                c = PIECE_CHARS[abs(p)]
                row += c if p > 0 else c.lower()
            if empty:
                row += str(empty)
            rows.append(row)
        ep = sq_name(self.ep) if self.ep >= 0 else '-'
        return '%s %s - %s %d %d' % ('/'.join(rows), 'w' if self.turn == WHITE else 'b', ep,
                                     self.halfmove, self.fullmove)

    def _ep_relevant(self):
        """En passant square counts for repetition only if a pawn could capture there."""
        if self.ep < 0:
            return False
        pawn = self.turn * PAWN
        for s in PAWN_ATTACKERS[0 if self.turn == WHITE else 1][self.ep]:
            if self.board[s] == pawn:
                return True
        return False

    # ------------------------------------------------------------ move generation
    def pseudo_moves(self):
        b = self.board
        turn = self.turn
        moves = []
        last_rank = SIZE - 1 if turn == WHITE else 0
        step = SIZE * turn
        for sq in range(NSQ):
            p = b[sq] * turn
            if p <= 0:
                continue
            if p == PAWN:
                f = sq % SIZE
                t = sq + step
                if 0 <= t < NSQ:
                    if b[t] == 0:
                        if t // SIZE == last_rank:
                            for pr in PROMO_PIECES:
                                moves.append(sq | (t << 6) | (pr << 12))
                        else:
                            moves.append(sq | (t << 6))
                    for df in (-1, 1):
                        if 0 <= f + df < SIZE:
                            c = t + df
                            if b[c] * turn < 0:
                                if c // SIZE == last_rank:
                                    for pr in PROMO_PIECES:
                                        moves.append(sq | (c << 6) | (pr << 12))
                                else:
                                    moves.append(sq | (c << 6))
            elif p == KNIGHT:
                for t in KNIGHT_TARGETS[sq]:
                    if b[t] * turn <= 0:
                        moves.append(sq | (t << 6))
            elif p == KING:
                for t in KING_TARGETS[sq]:
                    if b[t] * turn <= 0:
                        moves.append(sq | (t << 6))
            else:
                rays = BISHOP_RAYS[sq] if p == BISHOP else (ROOK_RAYS[sq] if p == ROOK else QUEEN_RAYS[sq])
                for ray in rays:
                    for t in ray:
                        q = b[t] * turn
                        if q > 0:
                            break
                        moves.append(sq | (t << 6))
                        if q < 0:
                            break
        return moves

    def _apply(self, m):
        """Return (new_board, new_ep, irreversible) without legality checks."""
        b = self.board[:]
        frm, to, promo = m & 63, (m >> 6) & 63, m >> 12
        p = b[frm]
        captured = b[to]
        b[to] = p
        b[frm] = 0
        ep = -1
        irreversible = captured != 0
        if p == PAWN or p == -PAWN:
            irreversible = True
            if promo:
                b[to] = promo * self.turn
        return b, ep, irreversible

    def legal_moves(self):
        if self._legal is None:
            legal = []
            turn = self.turn
            king = KING * turn
            for m in self.pseudo_moves():
                b, _, _ = self._apply(m)
                if not is_attacked(b, b.index(king), -turn):
                    legal.append(m)
            self._legal = legal
        return self._legal

    def make(self, m):
        b, ep, irreversible = self._apply(m)
        return Position(b, -self.turn, ep, 0 if irreversible else self.halfmove + 1,
                        self.fullmove + (1 if self.turn == BLACK else 0), self)

    def make_uci(self, s):
        m = parse_uci(s)
        if m not in self.legal_moves():
            raise ValueError('illegal move ' + s + ' in ' + self.fen())
        return self.make(m)

    # ------------------------------------------------------------ state queries
    def in_check(self):
        return is_attacked(self.board, self.board.index(KING * self.turn), -self.turn)

    def repetition_count(self):
        count = 1
        q = self.prev
        i = 1
        key = self.key
        while q is not None and i <= self.halfmove:
            if q.key == key:
                count += 1
            q = q.prev
            i += 1
        return count

    def insufficient_material(self):
        minors = []
        for sq, p in enumerate(self.board):
            a = abs(p)
            if a == 0 or a == KING:
                continue
            if a in (PAWN, ROOK, QUEEN):
                return False
            minors.append((a, sq))
        if len(minors) <= 1:
            return True
        # any number of bishops, all on squares of one colour, cannot mate
        if all(a == BISHOP for a, _ in minors):
            colours = {(sq % SIZE + sq // SIZE) % 2 for _, sq in minors}
            return len(colours) == 1
        return False

    def outcome(self):
        """None while the game is on, else (result, reason) where result is
        1 (white wins), -1 (black wins) or 0 (draw)."""
        if self._outcome is not False:
            return self._outcome
        res = None
        if not self.legal_moves():
            res = (-self.turn, 'checkmate') if self.in_check() else (0, 'stalemate')
        elif self.insufficient_material():
            res = (0, 'insufficient material')
        elif self.halfmove >= 100:
            res = (0, 'fifty-move rule')
        elif self.repetition_count() >= 3:
            res = (0, 'threefold repetition')
        self._outcome = res
        return res

    # ------------------------------------------------------------ notation
    def san(self, m):
        frm, to, promo = move_from(m), move_to(m), move_promo(m)
        p = abs(self.board[frm])
        capture = self.board[to] != 0
        if p == PAWN:
            s = (sq_name(frm)[0] + 'x' if capture else '') + sq_name(to)
            if promo:
                s += '=' + PIECE_CHARS[promo]
        else:
            s = PIECE_CHARS[p]
            others = [o for o in self.legal_moves() if o != m and move_to(o) == to
                      and abs(self.board[move_from(o)]) == p]
            if others:
                same_file = any(move_from(o) % SIZE == frm % SIZE for o in others)
                same_rank = any(move_from(o) // SIZE == frm // SIZE for o in others)
                if not same_file:
                    s += sq_name(frm)[0]
                elif not same_rank:
                    s += sq_name(frm)[1]
                else:
                    s += sq_name(frm)
            s += ('x' if capture else '') + sq_name(to)
        nxt = self.make(m)
        if nxt.in_check():
            s += '#' if not nxt.legal_moves() else '+'
        return s

    def __str__(self):
        lines = []
        for r in range(SIZE - 1, -1, -1):
            row = []
            for f in range(SIZE):
                p = self.board[sq_of(f, r)]
                c = PIECE_CHARS[abs(p)]
                row.append(c if p >= 0 else c.lower())
            lines.append('%d  %s' % (r + 1, ' '.join(row)))
        lines.append('   a b c d e f')
        return '\n'.join(lines)


def perft(pos, depth):
    if depth == 0:
        return 1
    moves = pos.legal_moves()
    if depth == 1:
        return len(moves)
    return sum(perft(pos.make(m), depth - 1) for m in moves)
