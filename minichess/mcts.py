"""PUCT Monte Carlo tree search (AlphaZero), batched across many trees."""
import math

import numpy as np
import torch

from .encode import encode_position, move_to_action, NUM_PLANES
from .game import SIZE


class Node:
    __slots__ = ('pos', 'moves', 'P', 'N', 'W', 'children', 'n', 'v', 'terminal', 'pending')

    def __init__(self, pos):
        self.pos = pos
        self.moves = None      # None until expanded
        self.P = self.N = self.W = self.children = None
        self.n = 0             # visits through this node's edges
        self.v = 0.0           # network value estimate (side to move's view)
        self.pending = False
        out = pos.outcome()
        # terminal value from the side to move's point of view
        self.terminal = None if out is None else float(out[0] * pos.turn)

    def expand(self, priors, value):
        self.moves = self.pos.legal_moves()
        k = len(self.moves)
        self.P = list(priors)
        self.N = [0] * k
        self.W = [0.0] * k
        self.children = [None] * k
        self.v = float(value)

    def q(self):
        """Mean value of this node from the side to move's view (best child Q if visited)."""
        if not self.n:
            return self.v
        return sum(self.W) / max(1, sum(self.N))

    def visit_policy(self):
        tot = sum(self.N)
        return [x / tot for x in self.N] if tot else [1.0 / len(self.N)] * len(self.N)


class NetEvaluator:
    """Batched network evaluation returning priors over legal moves and values."""

    def __init__(self, net, device='cpu'):
        self.net = net
        self.device = device
        self.buf = np.zeros((1024, NUM_PLANES, SIZE, SIZE), dtype=np.float32)

    @torch.inference_mode()
    def __call__(self, positions):
        n = len(positions)
        if n > len(self.buf):
            self.buf = np.zeros((n, NUM_PLANES, SIZE, SIZE), dtype=np.float32)
        x = self.buf[:n]
        for i, p in enumerate(positions):
            encode_position(p, x[i])
        if self.net.training:
            self.net.eval()
        logits, v = self.net(torch.from_numpy(x).to(self.device))
        logits = logits.float().cpu().numpy()
        v = v.float().cpu().numpy()
        priors = []
        for i, p in enumerate(positions):
            moves = p.legal_moves()
            idx = [move_to_action(m, p.turn) for m in moves]
            l = logits[i, idx]
            l = np.exp(l - l.max())
            priors.append((l / l.sum()).tolist())
        return priors, v.tolist()


class MCTSConfig:
    def __init__(self, c_puct=1.5, fpu_reduction=0.25, dirichlet_alpha=0.4,
                 dirichlet_eps=0.25, virtual_loss=1.0):
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.virtual_loss = virtual_loss


def add_dirichlet(node, cfg, rng=np.random):
    if node.moves is None or not node.moves:
        return
    noise = rng.dirichlet([cfg.dirichlet_alpha] * len(node.P))
    e = cfg.dirichlet_eps
    node.P = [(1 - e) * p + e * z for p, z in zip(node.P, noise)]


def _pick(node, cfg):
    P, N, W = node.P, node.N, node.W
    c = cfg.c_puct * math.sqrt(node.n + 1)
    fpu = node.v - cfg.fpu_reduction
    best, best_i = -1e9, 0
    for i in range(len(P)):
        n = N[i]
        s = (W[i] / n if n else fpu) + c * P[i] / (1 + n)
        if s > best:
            best, best_i = s, i
    return best_i


def _select(root, cfg):
    vl = cfg.virtual_loss
    node, path = root, []
    while node.terminal is None and node.moves is not None:
        i = _pick(node, cfg)
        path.append((node, i))
        node.N[i] += 1
        node.W[i] -= vl
        node.n += 1
        child = node.children[i]
        if child is None:
            child = Node(node.pos.make(node.moves[i]))
            node.children[i] = child
        node = child
    return path, node


def _backup(path, value, cfg):
    """value: from the leaf's side-to-move view."""
    vl = cfg.virtual_loss
    for node, i in reversed(path):
        value = -value
        node.W[i] += value + vl


def _undo(path, cfg):
    vl = cfg.virtual_loss
    for node, i in path:
        node.N[i] -= 1
        node.W[i] += vl
        node.n -= 1


def ensure_expanded(roots, evaluator):
    fresh = [r for r in roots if r.terminal is None and r.moves is None]
    if fresh:
        pri, val = evaluator([r.pos for r in fresh])
        for r, p, v in zip(fresh, pri, val):
            r.expand(p, v)


def run_search(roots, sims, evaluator, cfg, leaves_per_root=1):
    """Run simulations on every root (roots may be unexpanded). ``sims`` is an int
    or a list with one count per root. Trees are searched in lock-step so that
    network calls are batched."""
    if isinstance(sims, int):
        sims = [sims] * len(roots)
    target = {id(r): s for r, s in zip(roots, sims)}
    roots = [r for r in roots if r.terminal is None]
    ensure_expanded(roots, evaluator)
    done = {id(r): 0 for r in roots}
    active = list(roots)
    while active:
        batch = []  # (path, leaf)
        for r in active:
            for _ in range(leaves_per_root):
                if done[id(r)] >= target[id(r)]:
                    break
                path, leaf = _select(r, cfg)
                done[id(r)] += 1
                if leaf.terminal is not None:
                    _backup(path, leaf.terminal, cfg)
                elif leaf.pending:  # collision with a leaf already queued this round
                    _undo(path, cfg)
                else:
                    leaf.pending = True
                    batch.append((path, leaf))
        if batch:
            pri, val = evaluator([leaf.pos for _, leaf in batch])
            for (path, leaf), p, v in zip(batch, pri, val):
                leaf.pending = False
                leaf.expand(p, v)
                _backup(path, v, cfg)
        active = [r for r in active if done[id(r)] < target[id(r)]]


def choose_move(root, temperature=0.0, rng=np.random):
    """Pick a move index from root visit counts."""
    N = np.array(root.N, dtype=np.float64)
    if temperature <= 1e-3 or N.sum() == 0:
        best = np.flatnonzero(N == N.max())
        if len(best) > 1:  # tie-break on value
            qs = [root.W[i] / max(1, root.N[i]) for i in best]
            return int(best[int(np.argmax(qs))])
        return int(best[0])
    p = N ** (1.0 / temperature)
    p /= p.sum()
    return int(rng.choice(len(p), p=p))
