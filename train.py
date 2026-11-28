"""AlphaZero training loop for MiniChess6 (6x6, no rooks).

    # optional supervised bootstrap from teacher data, then self-play RL
    python train.py --bootstrap data/teacher_d2.npz --iterations 50

    # continue from a checkpoint (e.g. on Colab with a GPU)
    python train.py --init checkpoints/latest.pt --iterations 200 --games 256 --sims-full 200

Each iteration: play self-play games with MCTS + the current network, add the
positions to a replay buffer, train on random batches. Every few iterations the
network plays a short match against the classical alpha-beta engine so you can
watch it improve. Checkpoints go to checkpoints/, browser weights to web/weights.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from minichess.net import AZNet, save_checkpoint, load_checkpoint
from minichess.mcts import NetEvaluator, MCTSConfig
from minichess.selfplay import (SelfPlayConfig, ReplayBuffer, self_play, train_steps, arena,
                                MCTSPlayer, AlphaBetaPlayer, RandomPlayer)
from export_weights import export_json


def log(msg, path):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with open(path, 'a') as f:
        f.write(line + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--init', help='checkpoint to start from')
    ap.add_argument('--channels', type=int, default=48)
    ap.add_argument('--blocks', type=int, default=5)
    ap.add_argument('--bootstrap', nargs='*', default=[], help='teacher .npz files for supervised pre-training')
    ap.add_argument('--bootstrap-epochs', type=float, default=6.0)
    ap.add_argument('--iterations', type=int, default=50)
    ap.add_argument('--games', type=int, default=64, help='self-play games per iteration')
    ap.add_argument('--parallel', type=int, default=64, help='games played simultaneously (batch size)')
    ap.add_argument('--sims-full', type=int, default=128)
    ap.add_argument('--sims-fast', type=int, default=32)
    ap.add_argument('--p-full', type=float, default=0.3, help='fraction of moves searched fully (and recorded)')
    ap.add_argument('--buffer', type=int, default=150000)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--reuse', type=float, default=4.0, help='average times each new sample is trained on')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--arena-every', type=int, default=5)
    ap.add_argument('--arena-games', type=int, default=20)
    ap.add_argument('--arena-sims', type=int, default=200)
    ap.add_argument('--arena-opponents', default='random,ab1,ab2', help='comma list of random, ab1, ab2, ab3')
    ap.add_argument('--time-limit', type=float, default=0, help='stop after this many minutes (0 = no limit)')
    ap.add_argument('--out', default='checkpoints')
    ap.add_argument('--web-out', default='web/weights.json')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    logf = os.path.join(a.out, 'train_log.txt')
    t_start = time.time()

    start_iter = 0
    if a.init:
        net, data = load_checkpoint(a.init, device)
        start_iter = data.get('iteration', 0)
        log('loaded %s (iteration %d)' % (a.init, start_iter), logf)
    else:
        net = AZNet(a.channels, a.blocks).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    if a.init and 'optimizer' in data:
        try:
            opt.load_state_dict(data['optimizer'])
        except ValueError:
            pass
        for g in opt.param_groups:
            g['lr'] = a.lr
    nparams = sum(p.numel() for p in net.parameters())
    log('device=%s params=%d config=%s' % (device, nparams, net.config), logf)

    buf = ReplayBuffer(a.buffer)

    # ---------------------------------------------------- supervised bootstrap
    if a.bootstrap:
        for path in a.bootstrap:
            buf.load(path)
        steps = int(a.bootstrap_epochs * buf.size / a.batch)
        log('bootstrap: %d teacher positions, %d steps' % (buf.size, steps), logf)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr * 2, total_steps=steps)
        done = 0
        while done < steps:
            n = min(200, steps - done)
            lp = lv = 0.0
            for _ in range(n):
                p, v = train_steps(net, opt, buf, 1, a.batch, device, rng)
                sched.step()
                lp += p
                lv += v
            done += n
            log('  bootstrap step %d/%d  policy %.3f  value %.3f' % (done, steps, lp / n, lv / n), logf)
        for g in opt.param_groups:
            g['lr'] = a.lr
        save_checkpoint(os.path.join(a.out, 'bootstrap.pt'), net, extra={'iteration': 0})
        export_json(net, a.web_out)

    evaluator = NetEvaluator(net, device)
    sp_cfg = SelfPlayConfig(sims_full=a.sims_full, sims_fast=a.sims_fast, p_full=a.p_full,
                            parallel_games=a.parallel)

    def run_arena(it):
        player = MCTSPlayer(evaluator, a.arena_sims, MCTSConfig(), 'net')
        opps = [RandomPlayer() if o == 'random' else AlphaBetaPlayer(int(o[2:]))
                for o in a.arena_opponents.split(',') if o]
        for opp in opps:
            t = time.time()
            score, (w, d, l) = arena(player, opp, a.arena_games, seed=it)
            log('  arena vs %-14s score %.2f  (W%d D%d L%d)  %.0fs' % (opp.name, score, w, d, l, time.time() - t), logf)

    if a.bootstrap and a.arena_every:
        run_arena(0)

    # ---------------------------------------------------- self-play RL
    for it in range(start_iter + 1, start_iter + a.iterations + 1):
        if a.time_limit and (time.time() - t_start) / 60 > a.time_limit:
            log('time limit reached', logf)
            break
        t0 = time.time()
        samples, st = self_play(evaluator, a.games, sp_cfg, rng)
        t1 = time.time()
        buf.add(samples)
        steps = max(1, int(a.reuse * len(samples['z']) / a.batch))
        lp, lv = train_steps(net, opt, buf, steps, a.batch, device, rng)
        t2 = time.time()
        log('iter %d  games %d  pos %d  avg plies %.0f  W/B/D %d/%d/%d  %s  | buf %d  steps %d  '
            'loss p %.3f v %.3f  | selfplay %.0fs train %.0fs'
            % (it, st['games'], st['positions'], st['avg_plies'], st['white_wins'], st['black_wins'],
               st['draws'], st['reasons'], buf.size, steps, lp, lv, t1 - t0, t2 - t1), logf)
        save_checkpoint(os.path.join(a.out, 'latest.pt'), net, opt, extra={'iteration': it})
        if a.arena_every and it % a.arena_every == 0:
            save_checkpoint(os.path.join(a.out, 'iter_%04d.pt' % it), net, extra={'iteration': it})
            export_json(net, a.web_out)
            run_arena(it)
    export_json(net, a.web_out)
    log('done; weights exported to %s' % a.web_out, logf)


if __name__ == '__main__':
    main()
