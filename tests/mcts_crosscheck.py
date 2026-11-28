"""Compare Python MCTS visit counts with the JS MCTS on the same network and positions."""
import json, random, subprocess, sys
sys.path.insert(0, '.')
import torch
torch.set_num_threads(1)
from minichess.game import Position, move_uci
from minichess.net import load_checkpoint
from minichess.mcts import Node, NetEvaluator, MCTSConfig, run_search
from export_weights import export_json
net, _ = load_checkpoint(sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/bootstrap.pt')
export_json(net, '/tmp/mcts_w.json')
ev = NetEvaluator(net)
rnd = random.Random(5); cases = []
for g in range(6):
    pos = Position.start(); moves = []
    for _ in range(rnd.randint(0, 20)):
        if pos.outcome(): break
        m = rnd.choice(pos.legal_moves()); moves.append(move_uci(m)); pos = pos.make(m)
    if pos.outcome(): continue
    root = Node(pos); run_search([root], 300, ev, MCTSConfig())
    cases.append({'moves': moves, 'visits': {move_uci(m): n for m, n in zip(root.moves, root.N)}})
json.dump(cases, open('/tmp/mcts_cases.json', 'w'))
js = r"""
const MC=require('./web/engine.js'),fs=require('fs');
const net=new MC.Net(JSON.parse(fs.readFileSync('/tmp/mcts_w.json')));
const cases=JSON.parse(fs.readFileSync('/tmp/mcts_cases.json'));
for(const c of cases){let p=MC.Pos.start();for(const u of c.moves)p=p.make(p.legal().find(m=>MC.uci(m)===u));
const r=new MC.Node(p);new MC.MCTS(net).search(r,300);const v={};r.moves.forEach((m,i)=>v[MC.uci(m)]=r.N[i]);
let diff=0;for(const k in v)diff+=Math.abs(v[k]-c.visits[k]);
const top=o=>Object.entries(o).sort((a,b)=>b[1]-a[1])[0][0];
console.log('total |visit diff|',diff,'top py',top(c.visits),'top js',top(v));}
"""
print(subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout)
