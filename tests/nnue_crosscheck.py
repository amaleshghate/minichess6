"""Check the JS NNUE (incremental accumulators) against PyTorch."""
import json, subprocess, sys
import numpy as np, torch
sys.path.insert(0, '.')
from train_nnue import NNUE, batch_features, LUT
wpath = sys.argv[1] if len(sys.argv) > 1 else '/tmp/nnue_test/nnue.json'
js = r"""
const MC=require('./web/engine.js'),SF=require('./web/search.js'),fs=require('fs');
const nn=new SF.NNUE(JSON.parse(fs.readFileSync(process.argv[1])));
let seed=3;const rand=()=>(seed=(seed*16807)%2147483647)/2147483647;
const CH={0:'.',1:'P',2:'N',3:'B',4:'R',5:'Q',6:'K','-1':'p','-2':'n','-3':'b','-4':'r','-5':'q','-6':'k'};
const out=[];let maxInc=0;
for(let g=0;g<40;g++){const bd=new SF.Board(nn);bd.setup(MC.START_FEN);const fresh=new SF.Board(nn);
 const n=Math.floor(rand()*60);
 for(let i=0;i<n;i++){const ms=new SF.Search(bd,4).rootMoves();if(!ms.length)break;
   // also exercise make/unmake of a random other move first
   const x=ms[Math.floor(rand()*ms.length)];bd.make(x);bd.unmake();
   bd.make(ms[Math.floor(rand()*ms.length)]);}
 fresh.load(bd.b,bd.stm,0);
 const inc=nn.evaluate(bd.acc,bd.sp*bd.H2,bd.stm,bd.psq[bd.sp*2],bd.psq[bd.sp*2+1]),ref=nn.evaluate(fresh.acc,0,fresh.stm,fresh.psq[0],fresh.psq[1]);
 maxInc=Math.max(maxInc,Math.abs(inc-ref));
 let s='';for(let i=0;i<36;i++)s+=CH[bd.b[i]];out.push([s,bd.stm,inc]);}
console.log(JSON.stringify({maxInc,out}));
"""
r = json.loads(subprocess.run(['node', '-e', js, wpath], capture_output=True, text=True).stdout)
w = json.load(open(wpath))
import base64
dec = lambda k: torch.from_numpy(np.frombuffer(base64.b64decode(w[k]), dtype='<f4').copy())
m = NNUE(w['H'], w['L2'], w['L3'])
with torch.no_grad():
    m.ft.weight[:432] = dec('w1').view(432, -1); m.ft.weight[432] = 0; m.b1[:] = dec('b1')
    m.l2.weight[:] = dec('w2').view(m.l2.weight.shape); m.l2.bias[:] = dec('b2')
    m.l3.weight[:] = dec('w3').view(m.l3.weight.shape); m.l3.bias[:] = dec('b3')
    m.out.weight[:] = dec('w4').view(1, -1); m.out.bias[:] = dec('b4')
    m.psqt.weight[:432, 0] = dec('p1'); m.psqt.weight[432] = 0
boards = np.array([[int(LUT[ord(c)]) for c in s] for s, _, _ in r['out']], dtype=np.int64)
fw, fb = batch_features(torch.from_numpy(boards))
stm = torch.tensor([x[1] for x in r['out']])
with torch.no_grad():
    y = m(fw, fb, stm) * w['scale']
err = max(abs(float(y[i]) - r['out'][i][2]) for i in range(len(y)))
print('incremental vs refresh max diff %.2e cp | JS vs PyTorch max diff %.2e cp' % (r['maxInc'], err))
