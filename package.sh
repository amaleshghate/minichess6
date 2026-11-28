#!/bin/bash
# Build the distributable zip (run from the project root's parent or anywhere).
set -e
ROOT=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-/home/claude/minichess6.zip}
TMP=$(mktemp -d)
mkdir -p "$TMP/minichess6"
cd "$ROOT"
cp -r README.md MiniChess6_Colab.ipynb make_notebook.py train_nnue.py play.py train_overnight.py mc6tools.py \
      "Play.bat" "Train overnight.bat" train.py gen_teacher.py arena.py export_weights.py package.sh minichess "$TMP/minichess6/"
mkdir -p "$TMP/minichess6/web" "$TMP/minichess6/nnue" "$TMP/minichess6/data" "$TMP/minichess6/tests" "$TMP/minichess6/native" "$TMP/minichess6/logs"
cp native/minichess6.cpp native/build.sh native/minichess6.exe native/minichess6-avx2.exe "$TMP/minichess6/native/"
cp web/engine.js web/search.js web/datagen.js web/match.js web/index.template.html web/build.py web/play_offline.html "$TMP/minichess6/web/"
cp -r web/dist "$TMP/minichess6/web/"
cp nnue/nnue.json nnue/nnue.pt "$TMP/minichess6/nnue/"
cp data/sf_*.txt "$TMP/minichess6/data/"
cp tests/*.py tests/*.js "$TMP/minichess6/tests/"
find "$TMP" -name __pycache__ -prune -exec rm -rf {} +
rm -f "$OUT"
(cd "$TMP" && zip -qr "$OUT" minichess6)
rm -rf "$TMP"
ls -la "$OUT"
