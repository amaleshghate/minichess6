"""Play a match between a trained network and an opponent.

    python arena.py checkpoints/latest.pt --opponent ab2 --games 30 --sims 400
    python arena.py checkpoints/latest.pt --opponent checkpoints/iter_0010.pt

Opponents: random, ab1/ab2/ab3 (alpha-beta search depth), or another checkpoint.
"""
import argparse
import time

import torch

from minichess.net import load_checkpoint
from minichess.mcts import NetEvaluator, MCTSConfig
from minichess.selfplay import arena, MCTSPlayer, AlphaBetaPlayer, RandomPlayer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint')
    ap.add_argument('--opponent', default='ab2')
    ap.add_argument('--games', type=int, default=20)
    ap.add_argument('--sims', type=int, default=200)
    ap.add_argument('--opp-sims', type=int, default=None)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net, _ = load_checkpoint(a.checkpoint, device)
    me = MCTSPlayer(NetEvaluator(net, device), a.sims, MCTSConfig(), 'net')
    if a.opponent == 'random':
        opp = RandomPlayer()
    elif a.opponent.startswith('ab') and a.opponent[2:].isdigit():
        opp = AlphaBetaPlayer(int(a.opponent[2:]))
    else:
        onet, _ = load_checkpoint(a.opponent, device)
        opp = MCTSPlayer(NetEvaluator(onet, device), a.opp_sims or a.sims, MCTSConfig(), a.opponent)
    t = time.time()
    score, (w, d, l) = arena(me, opp, a.games, seed=a.seed)
    print('%s vs %s: score %.3f  (W%d D%d L%d)  %.0fs' % (a.checkpoint, opp.name, score, w, d, l, time.time() - t))


if __name__ == '__main__':
    main()
