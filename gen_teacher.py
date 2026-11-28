"""Generate bootstrap training data from the classical alpha-beta engine.

Optional: pure AlphaZero starts from a random network. Bootstrapping from a
teacher (as the original AlphaGo did) gets a usable bot much faster when compute
is limited. Example:

    python gen_teacher.py --games 400 --depth 2 --workers 2 --out data/teacher.npz
"""
import argparse
import multiprocessing as mp
import time

import numpy as np

from minichess.selfplay import teacher_games


def _work(args):
    n, depth, seed = args
    return teacher_games(n, depth=depth, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=400)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--workers', type=int, default=mp.cpu_count())
    ap.add_argument('--chunk', type=int, default=10, help='games per task')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='data/teacher.npz')
    a = ap.parse_args()
    tasks = [(min(a.chunk, a.games - i), a.depth, a.seed * 100003 + i) for i in range(0, a.games, a.chunk)]
    t0 = time.time()
    parts = []
    with mp.Pool(a.workers) as pool:
        for k, d in enumerate(pool.imap_unordered(_work, tasks)):
            parts.append(d)
            n = sum(len(p['z']) for p in parts)
            print('chunk %d/%d  positions %d  %.0fs' % (k + 1, len(tasks), n, time.time() - t0), flush=True)
    out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    np.savez_compressed(a.out, **out)
    print('saved', a.out, len(out['z']), 'positions')


if __name__ == '__main__':
    main()
