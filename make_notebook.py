"""Generate the self-contained Google Colab notebook (NNUE training pipeline)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ['web/engine.js', 'web/search.js', 'web/datagen.js', 'web/match.js', 'train_nnue.py']


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': text.strip('\n').splitlines(True)}


cells = [md('''
# MiniChess6: training the engine's neural network (NNUE) on Google Colab

Chess on a **6×6 board without rooks** (back rank `N B Q K B N`): no castling, pawns move one
square at a time (no double step, no en passant), promotion to queen, bishop or knight.

The bot works like Stockfish: an **alpha-beta search** (iterative deepening, transposition table,
null-move pruning, late-move reductions, quiescence search) whose leaf positions are scored by an
**NNUE**, a small neural network that updates incrementally as moves are made.

Training loop (one "round"):
1. **Generate data**: the engine plays itself; every quiet position is saved with its search score and the game result.
2. **Train** the NNUE to predict those scores and results (PyTorch).
3. **Match** the new network against the current one; keep it only if it wins.
4. Repeat. Each round's data comes from a stronger engine, so the labels keep improving.

Data generation runs on the CPU (Node.js), so CPU cores matter most; a GPU only speeds up step 2.
At the end, download `nnue.json` and load it in the web page with **Load NNUE weights**.
'''),
         md('## 1. Setup\nInstalls Node.js 20 (the engine runs on it) and writes the project files.'),
         code('''
import os, subprocess
if subprocess.run('node --version', shell=True, capture_output=True, text=True).stdout[:3] not in ('v20', 'v22'):
    !wget -q https://nodejs.org/dist/v20.18.0/node-v20.18.0-linux-x64.tar.xz && tar xf node-v20.18.0-linux-x64.tar.xz
    os.environ['PATH'] = os.getcwd() + '/node-v20.18.0-linux-x64/bin:' + os.environ['PATH']
!node --version
os.makedirs('web', exist_ok=True); os.makedirs('data', exist_ok=True); os.makedirs('nnue', exist_ok=True)
CPUS = os.cpu_count(); print('CPU cores:', CPUS)
''')]
for f in FILES:
    with open(os.path.join(HERE, f)) as fh:
        cells.append(code('%%%%writefile %s\n%s' % (f, fh.read())))

cells += [
    md('''
## 2. Check the engine
Move-generation test (perft from the start position must be 8 64 696 7459 98462) and a 3-second search.
'''),
    code('''
!node -e "const MC=require('./web/engine.js'),SF=require('./web/search.js');const b=new SF.Board();b.setup(MC.START_FEN);console.log([1,2,3,4,5].map(d=>SF.perft(b,d)).join(' '));const s=new SF.Search(b,20);const r=s.think({timeMs:3000});console.log('depth',r.depth,'nodes',r.nodes,'best',MC.uci(r.move))"
'''),
    md('''
## 3. Optional: keep files on Google Drive
Colab deletes local files when the session ends. Mount Drive to keep data and networks between sessions.
'''),
    code('''
USE_DRIVE = False  #@param {type:"boolean"}
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    !mkdir -p /content/drive/MyDrive/minichess6/data /content/drive/MyDrive/minichess6/nnue
    !rm -rf data nnue && ln -s /content/drive/MyDrive/minichess6/data data && ln -s /content/drive/MyDrive/minichess6/nnue nnue
'''),
    md('''
## 4. Starting point
To continue from the published engine, upload `nnue.json` and the `data/*.txt` files from the
project zip. Skip this cell to start from scratch (round 1 then uses the hand-crafted evaluation).
'''),
    code('''
from google.colab import files
up = files.upload()   # select nnue.json and/or data .txt files
for name in up:
    if name.endswith('.json'): os.replace(name, 'nnue/nnue.json')
    elif name.endswith('.txt'): os.replace(name, 'data/' + name)
!ls -la nnue data
'''),
    md('''
## 5. Training rounds
Each CPU core plays `GAMES_PER_CORE` self-play games. `DEPTH` and `NODES` set how deeply each
position is searched for its label (deeper gives better labels but runs slower). Training uses every
`.txt` file in `data/`, so data accumulates across rounds. A candidate network replaces the current
one only if it scores at least 50% against it.
'''),
    code('''
ROUNDS = 3            #@param {type:"integer"}
GAMES_PER_CORE = 400  #@param {type:"integer"}
DEPTH = 10            #@param {type:"integer"}
NODES = 40000         #@param {type:"integer"}
EPOCHS = 15           #@param {type:"integer"}
MATCH_GAMES = 40      #@param {type:"integer"}
MATCH_MS = 300        #@param {type:"integer"}
import glob, shutil, time
for rnd in range(ROUNDS):
    tag = time.strftime('%m%d_%H%M')
    cur = 'nnue/nnue.json' if os.path.exists('nnue/nnue.json') else None
    print(f'=== round {rnd + 1}: generating data with', cur or 'the hand-crafted evaluation')
    procs = [subprocess.Popen(['node', 'web/datagen.js', '--games', str(GAMES_PER_CORE), '--depth', str(DEPTH),
                               '--nodes', str(NODES), '--seed', f'{tag[-4:]}{i}', '--random-p', '0.02',
                               '--out', f'data/sf_{tag}_{i}.txt'] + (['--nnue', cur] if cur else []),
                              stdout=subprocess.DEVNULL) for i in range(CPUS)]
    for p in procs: p.wait()
    print('positions:', sum(1 for f in glob.glob('data/*.txt') for _ in open(f)))
    !python train_nnue.py data/*.txt --out nnue/candidate.json --epochs $EPOCHS --label "Colab {tag}"
    out = subprocess.run(['node', 'web/match.js', '--a', 'nnue/candidate.json', '--b', cur or 'hce',
                          '--games', str(MATCH_GAMES), '--ms', str(MATCH_MS)],
                         capture_output=True, text=True).stdout.strip().splitlines()[-1]
    print(out)
    if float(out.split('score ')[1].split('%')[0]) >= 50:
        if cur: shutil.copy(cur, f'nnue/previous_{tag}.json')
        shutil.copy('nnue/candidate.json', 'nnue/nnue.json'); print('-> new network accepted')
    else:
        print('-> kept the current network')
'''),
    md('''
## 6. Download
Open the web page (or `play_offline.html`) and click **Load NNUE weights (.json)**.
'''),
    code('''
files.download('nnue/nnue.json')
'''),
]

nb = {'cells': cells, 'metadata': {'colab': {'provenance': []},
                                   'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 0}
with open(os.path.join(HERE, 'MiniChess6_Colab.ipynb'), 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote MiniChess6_Colab.ipynb with', len(cells), 'cells')
