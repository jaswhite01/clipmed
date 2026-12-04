#!/usr/bin/env bash
# Model-backed smoke test: prediction, ETUDE export, ETUDE scoring, recount, label check.
#   bash scripts/smoke.sh [csv]   (default csv: tests/fixtures/smoke_input.csv)
# Overrides: CLIP_DIR, ETUDE_DIR, ETUDE_CONFIG, CLIP_MODEL_DIR, PY_CLIP, PY_ETUDE, CLIP_BASELINE, OUT.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
INPUT_CSV=${1:-$HERE/tests/fixtures/smoke_input.csv}
BASE=${CLIP_BASELINE:-$HOME/clip_baseline}
CLIP_DIR=${CLIP_DIR:-$HERE/external/clip}
ETUDE_DIR=${ETUDE_DIR:-$HERE/external/etude-engine}
MODEL_DIR=${CLIP_MODEL_DIR:?set CLIP_MODEL_DIR to the released model folder}
ETUDE_CONFIG=${ETUDE_CONFIG:-$HERE/configs/clip_sentence_attributes.conf}
if [ -x "$HERE/.venv-clip/bin/python" ]; then PY_CLIP=${PY_CLIP:-$HERE/.venv-clip/bin/python}; else PY_CLIP=${PY_CLIP:-$BASE/.venv-clip/bin/python}; fi
if [ -x "$HERE/.venv-etude/bin/python" ]; then PY_ETUDE=${PY_ETUDE:-$HERE/.venv-etude/bin/python}; else PY_ETUDE=${PY_ETUDE:-$BASE/.venv-etude/bin/python}; fi
OUT=${OUT:-$(mktemp -d)}
export PYTHONPATH=$HERE/src
mkdir -p "$OUT"

echo "== 1/6 ids file (one doc id per line, no header)"
"$PY_CLIP" -c "import sys,pandas as pd; pd.read_csv(sys.argv[1])['doc_id'].drop_duplicates().to_csv(sys.argv[2], index=False, header=False)" "$INPUT_CSV" "$OUT/ids.csv"

echo "== 2/6 baseline prediction (CPU)"
"$PY_CLIP" -m clipmed predict split --clip-dir "$CLIP_DIR" --model-dir "$MODEL_DIR" \
  --thresholds "$CLIP_DIR/clip_dnote_label_threshs.npy" --sentence-csv "$INPUT_CSV" \
  --ids-csv "$OUT/ids.csv" --out-dir "$OUT/pred" --split-name smoke --device cpu

echo "== 3/6 ETUDE export"
"$PY_ETUDE" -m clipmed scoring export --predictions "$OUT/pred/smoke_predictions.csv" --out-dir "$OUT/etude" --mode union

echo "== 4/6 ETUDE scoring"
"$PY_ETUDE" "$ETUDE_DIR/etude.py" \
  --reference-input "$OUT/etude/reference" --reference-config "$ETUDE_CONFIG" \
  --test-input "$OUT/etude/system" --test-config "$ETUDE_CONFIG" \
  --heed-whitespace --score-attributes --by-attribute -m TP FP TN FN Precision Recall F1 \
  --csv-out "$OUT/etude/scores.tsv" > "$OUT/etude/run.log" 2>&1

echo "== 5/6 ETUDE counts vs direct counts"
"$PY_CLIP" -m clipmed scoring recount --predictions "$OUT/pred/smoke_predictions.csv" --etude-tsv "$OUT/etude/scores.tsv" | tee "$OUT/compare.txt"
grep -q "ALL MATCH" "$OUT/compare.txt"

echo "== 6/6 labels followed through every step"
"$PY_CLIP" -m clipmed scoring follow-labels --input-csv "$INPUT_CSV" --predictions "$OUT/pred/smoke_predictions.csv" --etude-dir "$OUT/etude"

echo "SMOKE TEST PASSED (outputs in $OUT)"
