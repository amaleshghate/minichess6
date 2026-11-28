"""Train the NNUE evaluation for the MiniChess6 engine (native and browser use the same file).

    python train_nnue.py data/*.txt --out nnue/candidate.json --epochs 3 [--init nnue/nnue.pt]

Input lines come from the engine's self-play (native `datagen` or web/datagen.js):
    <36-char board, rank 1 first> <w|b> <search score, side to move's view, cp> <result for White 1|0.5|0>

Network (identical in native/minichess6.cpp and web/search.js):
    432 piece-square features per perspective -> H accumulator (shared weights, one per side,
    side-to-move first) -> clipped ReLU -> 16 -> 32 -> 1, plus a linear PSQT term
    (initialised to material values).  eval_cp = output * SCALE.
Loss: MSE between sigmoid(output) and lambda * sigmoid(score / SCALE) + (1 - lambda) * result.

Memory: positions are kept as 36 bytes each and turned into features batch by batch, so
millions of positions fit comfortably in RAM. Left-right mirroring is applied on the fly.
"""
import argparse
import base64
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

S = 6
NSQ = 36
NFEAT = 12 * NSQ
PAD = NFEAT
LUT = np.zeros(256, dtype=np.int8)
for ch, v in {'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6, 'p': -1, 'n': -2, 'b': -3, 'r': -4, 'q': -5, 'k': -6}.items():
    LUT[ord(ch)] = v
FLIP = np.array([(S - 1 - s // S) * S + s % S for s in range(NSQ)])
MIRROR = np.array([(s // S) * S + (S - 1 - s % S) for s in range(NSQ)])


def load(paths, max_positions=0, verbose=True):
    """Read data files (newest last). Returns boards (N,36) int8, stm, score, result (white's view)."""
    paths = sorted(paths, key=os.path.getmtime)
    chunks = []
    total = 0
    for p in reversed(paths):  # newest first so a cap keeps the most recent data
        with open(p, 'rb') as f:
            raw = f.read()
        lines = [l for l in raw.split(b'\n') if len(l) > 40]
        if not lines:
            continue
        boards = np.frombuffer(b''.join(l[:NSQ] for l in lines), dtype=np.uint8).reshape(-1, NSQ)
        rest = [l[NSQ + 1:].split() for l in lines]
        stm = np.array([1 if r[0] == b'w' else -1 for r in rest], dtype=np.int8)
        score = np.array([float(r[1]) for r in rest], dtype=np.float32)
        result = np.array([float(r[2]) for r in rest], dtype=np.float32)
        chunks.append((LUT[boards], stm, score, result))
        total += len(stm)
        if max_positions and total >= max_positions:
            break
    if not chunks:
        raise SystemExit('no training data found')
    boards, stm, score, result = (np.concatenate([c[i] for c in chunks]) for i in range(4))
    if max_positions:
        boards, stm, score, result = boards[:max_positions], stm[:max_positions], score[:max_positions], result[:max_positions]
    if verbose:
        print('loaded %d positions from %d files' % (len(stm), len(paths)), flush=True)
    return boards, stm, score, result


def batch_features(b):
    """b: (B,36) int64 tensor of pieces -> white- and black-perspective feature index tensors (B,36)."""
    sq = torch.arange(NSQ, device=b.device).expand_as(b)
    flip = torch.as_tensor(FLIP, device=b.device).expand_as(b)
    t = b.abs() - 1
    empty = b == 0
    fw = torch.where(b > 0, t, t + 6) * NSQ + sq
    fb = torch.where(b < 0, t, t + 6) * NSQ + flip
    fw = torch.where(empty, torch.full_like(fw, PAD), fw)
    fb = torch.where(empty, torch.full_like(fb, PAD), fb)
    return fw, fb


class NNUE(nn.Module):
    def __init__(self, H=128, L2=16, L3=32):
        super().__init__()
        self.H, self.L2, self.L3 = H, L2, L3
        self.ft = nn.EmbeddingBag(NFEAT + 1, H, mode='sum', padding_idx=PAD)
        self.b1 = nn.Parameter(torch.zeros(H))
        self.l2 = nn.Linear(2 * H, L2)
        self.l3 = nn.Linear(L2, L3)
        self.out = nn.Linear(L3, 1)
        # PSQT shortcut (as in Stockfish's NNUE): a linear piece-square term added to the output,
        # initialised with material values so the network starts out knowing what pieces are worth
        self.psqt = nn.EmbeddingBag(NFEAT + 1, 1, mode='sum', padding_idx=PAD)
        with torch.no_grad():
            self.ft.weight.normal_(0, 0.1)
            self.ft.weight[PAD].zero_()
            self.b1.fill_(0.5)
            vals = [100, 310, 320, 500, 900, 0]
            for own in (0, 1):
                for t in range(6):
                    self.psqt.weight[(own * 6 + t) * NSQ:(own * 6 + t + 1) * NSQ] = (1 if own == 0 else -1) * vals[t] / 250.0
            self.psqt.weight[PAD].zero_()

    def forward(self, fw, fb, stm):
        aw = self.ft(fw) + self.b1
        ab = self.ft(fb) + self.b1
        white = (stm > 0).unsqueeze(1)
        x = torch.cat([torch.where(white, aw, ab), torch.where(white, ab, aw)], dim=1).clamp(0, 1)
        x = self.l2(x).clamp(0, 1)
        x = self.l3(x).clamp(0, 1)
        pw, pb = self.psqt(fw).squeeze(1), self.psqt(fb).squeeze(1)
        ps = torch.where(stm > 0, pw - pb, pb - pw) / 2
        return self.out(x).squeeze(1) + ps


def b64(t):
    return base64.b64encode(np.ascontiguousarray(t.detach().cpu().numpy(), dtype='<f4').tobytes()).decode()


def export(model, path, scale, label=''):
    d = {'format': 'minichess6-nnue-v1', 'H': model.H, 'L2': model.L2, 'L3': model.L3, 'scale': scale,
         'label': label,
         'w1': b64(model.ft.weight[:NFEAT]), 'b1': b64(model.b1),
         'w2': b64(model.l2.weight), 'b2': b64(model.l2.bias),
         'w3': b64(model.l3.weight), 'b3': b64(model.l3.bias),
         'w4': b64(model.out.weight), 'b4': b64(model.out.bias),
         'p1': b64(model.psqt.weight[:NFEAT, 0])}
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(d, f)
    os.replace(tmp, path)


def train(paths, out, init=None, H=128, L2=16, L3=32, epochs=3, batch=4096, lr=2e-3, lam=0.7, scale=250.0,
          label='', max_positions=4_000_000, threads=0, log=print):
    torch.set_num_threads(threads or os.cpu_count() or 1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    boards, stm, score, result = load(paths, max_positions, verbose=False)
    res_stm = np.where(stm > 0, result, 1 - result).astype(np.float32)
    target = (lam / (1 + np.exp(-np.clip(score, -3000, 3000) / scale)) + (1 - lam) * res_stm).astype(np.float32)
    n = len(target)
    rng = np.random.default_rng(int(time.time()))
    perm = rng.permutation(n)
    nval = max(1, min(n // 10, max(2000, n // 50)))
    val, tr = perm[:nval], perm[nval:]
    B = torch.from_numpy(boards)
    STM = torch.from_numpy(stm.astype(np.int64))
    TGT = torch.from_numpy(target)
    mirror = torch.as_tensor(MIRROR)
    model = NNUE(H, L2, L3).to(device)
    if init and os.path.exists(init):
        sd = torch.load(init, map_location=device)
        try:
            model.load_state_dict(sd)
            log('  warm start from %s' % init)
        except RuntimeError:
            log('  could not warm start (different shape); training from scratch')
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = max(1, epochs * math.ceil(len(tr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)

    def run(idx, train_mode):
        model.train(train_mode)
        tot = 0.0
        for i in range(0, len(idx), batch):
            j = torch.from_numpy(idx[i:i + batch])
            b = B[j].long()
            if train_mode:
                flipm = torch.rand(len(j)) < 0.5
                b[flipm] = b[flipm][:, mirror]
            fw, fb = batch_features(b)
            with torch.set_grad_enabled(train_mode):
                p = torch.sigmoid(model(fw.to(device), fb.to(device), STM[j].to(device)))
                loss = ((p - TGT[j].to(device)) ** 2).mean()
            if train_mode:
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    model.ft.weight[PAD].zero_()
                    model.psqt.weight[PAD].zero_()
            tot += loss.item() * len(j)
        return tot / max(1, len(idx))

    log('  %d positions (%d validation), %.0fs to load' % (n, nval, time.time() - t0))
    best = run(val, False)
    log('  start: validation loss %.5f' % best)
    pt = os.path.splitext(out)[0] + '.pt'
    export(model, out, scale, label)
    torch.save(model.state_dict(), pt)
    for ep in range(epochs):
        rng.shuffle(tr)
        tl = run(tr, True)
        vl = run(val, False)
        log('  epoch %d/%d  train %.5f  validation %.5f  %.0fs' % (ep + 1, epochs, tl, vl, time.time() - t0))
        if vl < best:
            best = vl
            export(model, out, scale, label)
            torch.save(model.state_dict(), pt)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', nargs='+')
    ap.add_argument('--out', default='nnue/candidate.json')
    ap.add_argument('--init', help='warm start from a .pt checkpoint')
    ap.add_argument('--H', type=int, default=128)
    ap.add_argument('--L2', type=int, default=16)
    ap.add_argument('--L3', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--lam', type=float, default=0.7, help='weight of the search score vs the game result')
    ap.add_argument('--scale', type=float, default=250.0)
    ap.add_argument('--max-positions', type=int, default=4_000_000, help='use at most this many (newest) positions')
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    paths = sorted(set(sum([glob.glob(p) for p in a.data], [])))
    best = train(paths, a.out, a.init, a.H, a.L2, a.L3, a.epochs, a.batch, a.lr, a.lam, a.scale, a.label,
                 a.max_positions, log=lambda s: print(s, flush=True))
    print('best validation loss %.5f; exported %s' % (best, a.out))


if __name__ == '__main__':
    main()
