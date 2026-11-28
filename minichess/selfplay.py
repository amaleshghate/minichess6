"""Self-play data generation, replay buffer, training step and arena matches."""
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from .game import Position, WHITE
from .encode import (encode_position, move_to_action, NUM_PLANES, NUM_ACTIONS,
                     MIRROR_ACTION)
from .mcts import Node, MCTSConfig, run_search, ensure_expanded, add_dirichlet, choose_move
from .alphabeta import Searcher, softmax_policy

MAXM = 96  # max legal moves stored per position


def pack_position(pos):
    x = encode_position(pos)
    u = x.astype(np.uint8)
    u[14] = min(pos.halfmove, 100)
    return u


def unpack_planes(u8):
    x = u8.astype(np.float32)
    x[:, 14] /= 100.0
    return x


class SelfPlayConfig:
    def __init__(self, sims_full=128, sims_fast=32, p_full=0.3, temp_plies=12,
                 max_plies=200, resign_threshold=-0.95, resign_disable_frac=0.2,
                 parallel_games=64, mcts=None):
        self.sims_full = sims_full
        self.sims_fast = sims_fast
        self.p_full = p_full
        self.temp_plies = temp_plies
        self.max_plies = max_plies
        self.resign_threshold = resign_threshold
        self.resign_disable_frac = resign_disable_frac
        self.parallel_games = parallel_games
        self.mcts = mcts or MCTSConfig()


class _Game:
    def __init__(self, cfg, rng):
        self.root = Node(Position.start())
        self.records = []  # (planes, idx, probs, turn)
        self.ply = 0
        self.can_resign = rng.random() >= cfg.resign_disable_frac
        self.result = None
        self.reason = None


def self_play(evaluator, n_games, cfg, rng=None):
    """Play ``n_games`` self-play games. Returns (samples dict, stats dict)."""
    rng = rng or np.random.default_rng()
    games, finished = [], []
    started = 0
    while started < min(cfg.parallel_games, n_games):
        games.append(_Game(cfg, rng))
        started += 1
    while games:
        full = [rng.random() < cfg.p_full for _ in games]
        roots = [g.root for g in games]
        ensure_expanded(roots, evaluator)
        for g, f in zip(games, full):
            if f:
                add_dirichlet(g.root, cfg.mcts, rng)
        # with tree reuse the root already holds visits: search up to the target total
        sims = [(cfg.sims_full if f else cfg.sims_fast) - (sum(g.root.N) if g.root.N else 0)
                for g, f in zip(games, full)]
        sims = [max(s, 8 if f else 1) for s, f in zip(sims, full)]
        run_search(roots, sims, evaluator, cfg.mcts)
        still = []
        for g, f in zip(games, full):
            root = g.root
            if f:
                idx = [move_to_action(m, root.pos.turn) for m in root.moves]
                g.records.append((pack_position(root.pos), idx, root.visit_policy(), root.pos.turn))
            # resignation
            best_q = max((root.W[i] / root.N[i]) for i in range(len(root.N)) if root.N[i] > 0)
            if g.can_resign and best_q < cfg.resign_threshold:
                g.result, g.reason = -root.pos.turn, 'resign'
            else:
                i = choose_move(root, 1.0 if g.ply < cfg.temp_plies else 0.0, rng)
                child = root.children[i] or Node(root.pos.make(root.moves[i]))
                g.root = child
                g.ply += 1
                out = child.pos.outcome()
                if out is not None:
                    g.result, g.reason = out
                elif g.ply >= cfg.max_plies:
                    g.result, g.reason = 0, 'max plies'
            if g.result is None:
                still.append(g)
            else:
                finished.append(g)
                if started < n_games:
                    still.append(_Game(cfg, rng))
                    started += 1
        games = still
    # assemble samples
    planes, pidx, pprob, z = [], [], [], []
    for g in finished:
        for x, idx, probs, turn in g.records:
            planes.append(x)
            a = np.zeros(MAXM, dtype=np.int16)
            p = np.zeros(MAXM, dtype=np.float16)
            k = min(len(idx), MAXM)
            a[:k] = idx[:k]
            p[:k] = probs[:k]
            pidx.append(a)
            pprob.append(p)
            z.append(float(g.result * turn))
    stats = {
        'games': len(finished),
        'positions': len(planes),
        'avg_plies': float(np.mean([g.ply for g in finished])) if finished else 0,
        'white_wins': sum(g.result == 1 for g in finished),
        'black_wins': sum(g.result == -1 for g in finished),
        'draws': sum(g.result == 0 for g in finished),
        'reasons': dict(Counter(g.reason for g in finished)),
    }
    samples = {
        'planes': np.array(planes, dtype=np.uint8).reshape(-1, NUM_PLANES, 6, 6),
        'pidx': np.array(pidx, dtype=np.int16).reshape(-1, MAXM),
        'pprob': np.array(pprob, dtype=np.float16).reshape(-1, MAXM),
        'z': np.array(z, dtype=np.float32),
    }
    return samples, stats


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.planes = np.zeros((capacity, NUM_PLANES, 6, 6), dtype=np.uint8)
        self.pidx = np.zeros((capacity, MAXM), dtype=np.int16)
        self.pprob = np.zeros((capacity, MAXM), dtype=np.float16)
        self.z = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add(self, s):
        n = len(s['z'])
        for i in range(n):
            j = self.ptr
            self.planes[j] = s['planes'][i]
            self.pidx[j] = s['pidx'][i]
            self.pprob[j] = s['pprob'][i]
            self.z[j] = s['z'][i]
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, rng):
        ix = rng.integers(0, self.size, size=batch)
        return self.planes[ix], self.pidx[ix], self.pprob[ix], self.z[ix]

    def save(self, path):
        np.savez_compressed(path, planes=self.planes[:self.size], pidx=self.pidx[:self.size],
                            pprob=self.pprob[:self.size], z=self.z[:self.size])

    def load(self, path):
        d = np.load(path)
        self.add({k: d[k] for k in ('planes', 'pidx', 'pprob', 'z')})


def train_steps(net, optimizer, buffer, steps, batch_size, device, rng, value_weight=1.0):
    """Run SGD steps on replay-buffer samples (with random left-right mirroring)."""
    net.train()
    tot_p = tot_v = 0.0
    for _ in range(steps):
        planes, pidx, pprob, z = buffer.sample(batch_size, rng)
        x = unpack_planes(planes)
        pidx = pidx.astype(np.int64)
        mirror = rng.random(batch_size) < 0.5
        x[mirror] = x[mirror][..., ::-1]
        pidx[mirror] = MIRROR_ACTION[pidx[mirror]]
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(device)
        target = torch.zeros(batch_size, NUM_ACTIONS, device=device)
        target.scatter_add_(1, torch.from_numpy(pidx).to(device),
                            torch.from_numpy(pprob.astype(np.float32)).to(device))
        zt = torch.from_numpy(z).to(device)
        logits, v = net(xt)
        loss_p = -(target * F.log_softmax(logits, dim=1)).sum(1).mean()
        loss_v = F.mse_loss(v, zt)
        loss = loss_p + value_weight * loss_v
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        tot_p += loss_p.item()
        tot_v += loss_v.item()
    return tot_p / max(1, steps), tot_v / max(1, steps)


# ------------------------------------------------------------------ teacher data
def teacher_games(n_games, depth=1, temp_cp=75.0, play_temp_cp=40.0, random_move_p=0.03,
                  max_plies=150, value_mix=0.5, seed=None):
    """Generate bootstrap data from the classical engine: policy target = softmax of
    move scores; value target = mix of game result and tanh(score / 300cp)."""
    rnd = random.Random(seed)
    s = Searcher()
    planes, pidx, pprob, z = [], [], [], []
    for _ in range(n_games):
        pos = Position.start()
        recs = []
        result = None
        for ply in range(max_plies):
            out = pos.outcome()
            if out is not None:
                result = out[0]
                break
            moves = pos.legal_moves()
            scores = s.score_moves(pos, depth)
            pol = softmax_policy(scores, temp_cp)
            idx = [move_to_action(m, pos.turn) for m in moves]
            recs.append((pack_position(pos), idx, pol, pos.turn, max(scores)))
            if rnd.random() < random_move_p:
                m = rnd.choice(moves)
            else:
                pp = softmax_policy(scores, play_temp_cp)
                m = rnd.choices(moves, weights=pp)[0]
            pos = pos.make(m)
        if result is None:
            out = pos.outcome()
            result = out[0] if out else 0
        for x, idx, pol, turn, best in recs:
            a = np.zeros(MAXM, dtype=np.int16)
            p = np.zeros(MAXM, dtype=np.float16)
            k = min(len(idx), MAXM)
            a[:k] = idx[:k]
            p[:k] = pol[:k]
            planes.append(x)
            pidx.append(a)
            pprob.append(p)
            zz = value_mix * result * turn + (1 - value_mix) * float(np.tanh(best / 300.0))
            z.append(zz)
    return {
        'planes': np.array(planes, dtype=np.uint8).reshape(-1, NUM_PLANES, 6, 6),
        'pidx': np.array(pidx, dtype=np.int16).reshape(-1, MAXM),
        'pprob': np.array(pprob, dtype=np.float16).reshape(-1, MAXM),
        'z': np.array(z, dtype=np.float32),
    }


# ------------------------------------------------------------------ arena
class MCTSPlayer:
    def __init__(self, evaluator, sims, cfg=None, name='mcts'):
        self.evaluator, self.sims, self.cfg, self.name = evaluator, sims, cfg or MCTSConfig(), name


class AlphaBetaPlayer:
    def __init__(self, depth, name=None):
        self.depth = depth
        self.name = name or 'alphabeta-d%d' % depth
        self.searcher = Searcher()


class RandomPlayer:
    name = 'random'


def _random_openings(n, plies, rng):
    ops = []
    for _ in range(n):
        pos = Position.start()
        for _ in range(plies):
            pos = pos.make(rng.choice(pos.legal_moves()))
        ops.append(pos)
    return ops


def arena(player_a, player_b, n_games=20, opening_plies=2, max_plies=200, seed=0):
    """Play n_games (colours alternate, each random opening played twice).
    Returns score of player_a in [0, 1] and W/D/L counts."""
    rng = random.Random(seed)
    openings = _random_openings((n_games + 1) // 2, opening_plies, rng)
    games = []
    for i in range(n_games):
        a_white = i % 2 == 0
        games.append({'pos': openings[i // 2], 'white': player_a if a_white else player_b,
                      'black': player_b if a_white else player_a, 'a_white': a_white, 'ply': 0,
                      'result': None})
    live = list(games)
    while live:
        # group games by the player to move so MCTS searches are batched
        by_player = {}
        for g in live:
            pl = g['white'] if g['pos'].turn == WHITE else g['black']
            by_player.setdefault(id(pl), (pl, []))[1].append(g)
        for pl, gs in by_player.values():
            if isinstance(pl, MCTSPlayer):
                roots = [Node(g['pos']) for g in gs]
                run_search(roots, pl.sims, pl.evaluator, pl.cfg)
                for g, r in zip(gs, roots):
                    g['pos'] = g['pos'].make(r.moves[choose_move(r)])
            elif isinstance(pl, AlphaBetaPlayer):
                for g in gs:
                    m, _ = pl.searcher.best_move(g['pos'], pl.depth, rng)
                    g['pos'] = g['pos'].make(m)
            else:
                for g in gs:
                    g['pos'] = g['pos'].make(rng.choice(g['pos'].legal_moves()))
        nxt = []
        for g in live:
            g['ply'] += 1
            out = g['pos'].outcome()
            if out is not None:
                g['result'] = out[0]
            elif g['ply'] >= max_plies:
                g['result'] = 0
            else:
                nxt.append(g)
        live = nxt
    w = d = l = 0
    for g in games:
        r = g['result'] if g['a_white'] else -g['result']
        w += r == 1
        d += r == 0
        l += r == -1
    return (w + 0.5 * d) / n_games, (w, d, l)
