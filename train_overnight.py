"""Overnight self-training for the MiniChess6 engine.

    python train_overnight.py --hours 8

Repeats rounds until the time is up:
  1. self-play: the native engine (current best network) plays itself on every CPU core and
     saves each quiet position with its search score and the game result (data/*.txt)
  2. training: the network is fine-tuned on the newest positions (PyTorch, CPU is fine)
  3. gating match: the new network plays the current best; it replaces it only if it scores
     at least --accept percent
The best network is always nnue/nnue.json (and nnue/nnue.pt). Stopping and restarting is safe:
data and the best network are kept. The local app (play.py) picks up a new network automatically
at the start of its next search. Progress is written to logs/overnight.log.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

from mc6tools import ROOT, NO_WINDOW, find_engine, cpu_count, keep_awake, Log

NNUE_DIR = os.path.join(ROOT, 'nnue')
DATA_DIR = os.path.join(ROOT, 'data')
BEST, BEST_PT = os.path.join(NNUE_DIR, 'nnue.json'), os.path.join(NNUE_DIR, 'nnue.pt')
CAND, CAND_PT = os.path.join(NNUE_DIR, 'candidate.json'), os.path.join(NNUE_DIR, 'candidate.pt')


def run_stream(cmd, log, prefix='  '):
    """Run a command, echo its output to the log, return all output lines."""
    lines = []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         creationflags=NO_WINDOW)
    try:
        for line in p.stdout:
            line = line.rstrip()
            lines.append(line)
            log(prefix + line)
    except KeyboardInterrupt:
        p.terminate()
        raise
    p.wait()
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--hours', type=float, default=8.0, help='total training time')
    ap.add_argument('--threads', type=int, default=0, help='CPU threads to use (default: all)')
    ap.add_argument('--round-minutes', type=float, default=35, help='self-play time per round')
    ap.add_argument('--nodes', type=int, default=30000, help='search nodes per move when labelling positions')
    ap.add_argument('--epochs', type=int, default=3, help='training passes over the data per round')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--max-positions', type=int, default=4_000_000, help='train on at most this many newest positions')
    ap.add_argument('--match-games', type=int, default=200)
    ap.add_argument('--match-nodes', type=int, default=30000)
    ap.add_argument('--accept', type=float, default=52.0, help='score (%%) the new network needs against the best')
    ap.add_argument('--reserve-minutes', type=float, default=15, help='time kept for training + match after self-play')
    a = ap.parse_args()

    log = Log(os.path.join(ROOT, 'logs', 'overnight.log'))
    try:
        import torch  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        log('PyTorch is missing. Install it with:  python -m pip install torch numpy')
        sys.exit(1)
    from train_nnue import train

    exe = find_engine()
    threads = a.threads or cpu_count()
    deadline = time.time() + a.hours * 3600
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.join(NNUE_DIR, 'history'), exist_ok=True)
    keep_awake(True)
    log('Keep the laptop plugged in with the lid open (closing the lid makes Windows sleep and pauses training).')
    log('=== overnight training: %.1f h, %d threads, engine %s' % (a.hours, threads, os.path.basename(exe)))
    log('best network: %s' % (BEST if os.path.exists(BEST) else 'none yet (hand-crafted evaluation)'))
    rnd = 0
    accepted = 0
    try:
        while True:
            left = deadline - time.time()
            selfplay_s = min(a.round_minutes * 60, left - a.reserve_minutes * 60)
            if selfplay_s < min(5 * 60, a.round_minutes * 60):
                log('not enough time left for another round')
                break
            rnd += 1
            stamp = time.strftime('%Y%m%d_%H%M%S')
            cur = BEST if os.path.exists(BEST) else 'hce'
            log('--- round %d: self-play for %.0f min with %s' % (rnd, selfplay_s / 60, os.path.basename(cur)))
            out = os.path.join(DATA_DIR, 'native_%s.txt' % stamp)
            run_stream([exe, 'datagen', 'games=100000000', 'seconds=%d' % selfplay_s, 'threads=%d' % threads,
                        'nodes=%d' % a.nodes, 'random=0.02', 'seed=%d' % int(time.time()), 'eval=' + cur,
                        'out=' + out], log)
            files = glob.glob(os.path.join(DATA_DIR, '*.txt'))
            log('training on the newest %d positions max (%d data files)' % (a.max_positions, len(files)))
            train(files, CAND, init=BEST_PT if os.path.exists(BEST_PT) else None, epochs=a.epochs, lr=a.lr,
                  label='round %d (%s)' % (rnd, stamp), max_positions=a.max_positions, threads=threads, log=log)
            log('gating match: candidate vs %s, %d games' % (os.path.basename(cur), a.match_games))
            lines = run_stream([exe, 'match', 'a=' + CAND, 'b=' + cur, 'games=%d' % a.match_games,
                                'nodes=%d' % a.match_nodes, 'threads=%d' % threads, 'seed=%d' % rnd], log)
            m = [re.search(r'score ([\d.]+)%', l) for l in lines]
            m = [x for x in m if x]
            score = float(m[-1].group(1)) if m else 0.0
            if score >= a.accept or cur == 'hce' and score >= 50:
                # atomic replace so a running play.py never reads a half-written file
                shutil.copy(CAND, BEST + '.tmp'); os.replace(BEST + '.tmp', BEST)
                shutil.copy(CAND_PT, BEST_PT + '.tmp'); os.replace(BEST_PT + '.tmp', BEST_PT)
                shutil.copy(CAND, os.path.join(NNUE_DIR, 'history', 'round_%s.json' % stamp))
                accepted += 1
                log('round %d: ACCEPTED (%.1f%%) -> new best network' % (rnd, score))
            else:
                log('round %d: rejected (%.1f%% < %.1f%%), keeping the current network' % (rnd, score, a.accept))
            with open(os.path.join(ROOT, 'logs', 'status.json'), 'w') as f:
                json.dump({'round': rnd, 'accepted': accepted, 'last_score': score, 'time': stamp}, f)
    except KeyboardInterrupt:
        log('stopped by user')
    except Exception:
        import traceback
        log('ERROR - training stopped:\n' + traceback.format_exc())
        raise
    finally:
        keep_awake(False)
    log('=== finished: %d rounds, %d new networks accepted; best network is nnue/nnue.json' % (rnd, accepted))


if __name__ == '__main__':
    main()
