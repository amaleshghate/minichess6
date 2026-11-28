"""Write positions + Python results so tests/crosscheck.js can compare the JS engine."""
import json, random, sys
import numpy as np, torch
sys.path.insert(0, '.')
from minichess.game import Position, perft, move_uci
from minichess.net import AZNet
from minichess.encode import encode_position, move_to_action
from export_weights import export_json

rnd = random.Random(7)
cases = []
for g in range(150):
    pos = Position.start(); moves = []
    for ply in range(rnd.randint(0, 60)):
        if pos.outcome(): break
        m = rnd.choice(pos.legal_moves()); moves.append(move_uci(m)); pos = pos.make(m)
    out = pos.outcome()
    cases.append({'moves': moves, 'fen': pos.fen(), 'perft2': perft(pos, 2) if not out else 0,
                  'san': sorted(pos.san(m) for m in pos.legal_moves()),
                  'actions': sorted(move_to_action(m, pos.turn) for m in pos.legal_moves()),
                  'outcome': out[1] if out else None,
                  'planes': encode_position(pos).ravel().tolist()})
torch.manual_seed(0)
net = AZNet(48, 5)
for m in net.modules():  # make BN statistics non-trivial so folding is tested
    if isinstance(m, torch.nn.BatchNorm2d):
        m.running_mean.uniform_(-0.5, 0.5); m.running_var.uniform_(0.5, 2.0)
        m.weight.data.uniform_(0.5, 1.5); m.bias.data.uniform_(-0.2, 0.2)
net.eval()
export_json(net, 'tests/random_weights.json')
with torch.no_grad():
    xs = torch.from_numpy(np.stack([np.array(c['planes'], dtype=np.float32).reshape(16, 6, 6) for c in cases[:20]]))
    lg, v = net(xs)
for i, c in enumerate(cases[:20]):
    c['value'] = float(v[i]); c['logits'] = lg[i].tolist()
json.dump({'perft_start': [perft(Position.start(), d) for d in range(1, 5)], 'cases': cases}, open('tests/crosscheck.json', 'w'))
print('ok', len(cases))
