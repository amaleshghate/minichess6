# MiniChess6

A Stockfish-style chess engine for **6×6 chess without rooks**. It uses a deep alpha-beta search
scored by an **NNUE** neural network that trains itself on positions from its own games. The engine
runs as a multi-threaded native C++ program and as a JavaScript engine in the browser, behind one
playable board with live analysis and move-by-move game review.

```
6  n b q k b n        Ordinary chess, except:
5  p p p p p p        - no castling (there are no rooks)
4  . . . . . .        - pawns move one square only (no double step, no en passant)
3  . . . . . .        - promotion to queen, bishop or knight
2  P P P P P P        - checkmate wins; stalemate, threefold repetition, the fifty-move
1  N B Q K B N          rule and insufficient material are draws
   a b c d e f        FEN: nbqkbn/pppppp/6/6/PPPPPP/NBQKBN w - - 0 1
```

## Quick start

**Play in the browser, no install:** download [`web/play_offline.html`](web/play_offline.html) and
open it. The network is embedded in the page.

**Play against the native engine** (about 5× faster per core, uses all cores but one):

| | Command |
| --- | --- |
| Windows | double-click `Play.bat` (uses the prebuilt `native/minichess6*.exe`) |
| Linux / macOS | `python3 play.py` (builds the engine with `native/build.sh`; needs g++ or clang++) |

Both open `http://localhost:8765` with the same board as the offline page.

**Train it overnight:** double-click `Train overnight.bat`, or run
`python3 train_overnight.py --hours 8` (needs `torch` and `numpy`). A Colab notebook,
[`MiniChess6_Colab.ipynb`](MiniChess6_Colab.ipynb), runs the same loop in the cloud.

## How it works

### Search

Negamax alpha-beta in the style of Stockfish (`web/search.js`, ported to `native/minichess6.cpp`):

- principal-variation search, iterative deepening, aspiration windows
- transposition table with Zobrist hashing
- move ordering: TT move, MVV-LVA captures, killer moves, history heuristic
- null-move pruning, late-move reductions, reverse futility, futility and late-move pruning
- check extensions and mate-distance pruning
- quiescence search over captures and queen promotions, with full check evasions
- repetition, fifty-move and insufficient-material draws inside the tree
- Lazy SMP multi-threading in the native engine

**Time management.** Each strength level is an average thinking time. After every completed
depth the engine checks whether its best move changed recently and whether its evaluation is
falling. While either is unsettled it keeps thinking, up to 4× the average; once both settle it
plays at once. A single legal move or a forced mate is played immediately.

### Evaluation: NNUE

- inputs: 432 piece-square features per perspective (own/enemy × 6 piece types × 36 squares)
- a 128-wide feature transformer per side with shared weights; its accumulators are updated
  incrementally on every make/unmake instead of being recomputed
- side to move first: 256 → clipped ReLU → 16 → 32 → 1, plus a linear PSQT term initialised
  with material values
- trained in PyTorch (`train_nnue.py`) to predict `λ·sigmoid(score / 250) + (1 − λ)·result`

### Self-training loop

`train_overnight.py` repeats rounds until time runs out:

1. **Self-play** on all cores from randomised openings. Every quiet position (not in check, best
   move not a capture) is saved with its search score and the game result, and mirrored left to
   right.
2. **Train** the network, warm-started from the current best, on the newest positions.
3. **Gate:** the candidate plays 200 games against the current best and replaces it only if it
   scores at least 52%. Accepted networks are archived in `nnue/history/`.

Each round's data is labelled by the best engine so far, so the labels improve as the network does.
The first round's labels came from a hand-crafted evaluation.

## Results

| Match | Games | Score |
| --- | --- | --- |
| Overnight network vs previous best (gating match) | 200 | 54.5% (+88 =42 −70), about +31 Elo (95% interval −11 to +75) |
| NNUE vs hand-crafted evaluation, 1 s per move | 16 | 53%, mostly draws |
| NNUE vs hand-crafted evaluation, 300 ms per move | 24 | 56% |
| NNUE vs hand-crafted evaluation, equal nodes | 40 | 59% |

- **Speed:** about 750k positions/s with the hand-crafted evaluation and 270k/s with the NNUE on
  one core in Node.js; depth 12–15 at 3 s per move.
- **Training data:** about 436k self-play positions. One overnight round on a 12-thread laptop
  produced 224k of them in 35 minutes.
- **Endgames:** mates a lone king with K+Q, K+B+B and K+B+N.

The NNUE gives a modest edge; search depth still carries most of the strength. Strength against
human players has not been measured.

## Testing

| Test | What it checks |
| --- | --- |
| `node tests/search_test.js` | fast make/unmake move generator vs the reference rules engine (perft 8, 64, 696, 7459, 98462 from the start), mate finding, speed |
| `node tests/native_crosscheck.js <engine> nnue/nnue.json` | native engine vs JavaScript engine: perft and NNUE evaluation on random positions |
| `python tests/nnue_crosscheck.py nnue/nnue.json` | JavaScript NNUE with incremental accumulators vs PyTorch |
| `python tests/make_crosscheck.py`, then `node tests/crosscheck.js` | JavaScript rules and AlphaZero network vs the Python versions |
| `python tests/mcts_crosscheck.py` | JavaScript MCTS vs Python MCTS |
| `tests/ui_test*.py` | the board page in a headless browser (Playwright) |

## Repository layout

| Path | Contents |
| --- | --- |
| `native/minichess6.cpp` | native engine: search, NNUE, Lazy SMP, UCI-style protocol, `datagen`, `match`, `perft`, `bench` |
| `native/build.sh`, `native/*.exe` | build script; prebuilt Windows binaries (generic and AVX2) |
| `web/search.js` | alpha-beta search, NNUE inference, hand-crafted evaluation, Web Worker protocol |
| `web/engine.js` | reference rules engine: legal moves, SAN, draws |
| `web/datagen.js`, `web/match.js` | self-play data generation and engine matches in Node.js |
| `web/index.template.html`, `web/build.py` | board page source and build script |
| `web/play_offline.html`, `web/dist/` | built pages (single file / hosted version) |
| `nnue/nnue.json`, `nnue/nnue.pt` | current best network (JSON for the engines, PyTorch for warm starts) |
| `train_nnue.py`, `train_overnight.py` | NNUE trainer and the overnight self-training loop |
| `play.py`, `mc6tools.py`, `*.bat` | local app connecting the board to the native engine |
| `minichess/`, `train.py`, `arena.py` | the AlphaZero-style (MCTS + policy-value network) pipeline tried first |

Training data (`data/*.txt`, about 30 MB) is not included; `web/datagen.js` or the native
`datagen` command regenerates it.

To use another network on the board page, click **Load NNUE weights**, or rebuild the pages with
`python web/build.py path/to/nnue.json`.
