# Run order

One exact command per stage, listed in logical order. This is not strictly run order: stage 3 uses the converted `ctrl_1337` model, so stages 7a and 8 must be run for that seed first. Real data (MIMIC notes, prediction files, label sheets, checkpoints, model weights) is never part of this repo; every input a stage names comes from you. Run all commands from the repo root. Saved results are the files in `numbers/`: counts, scores, and a dummy-run golden output.

## Data and GPU per stage
Restricted data is PhysioNet data (MIMIC notes, the CLIP release) or any file made from it.

| Stages | Restricted data | GPU |
|---|---|---|
| 3, 7a, 7b, 7c, 9a, 9b | yes | yes |
| 1a, 1b, 2a, 4a, 4b, 5a, 5b, 5c, 6a, 6b, 6c, 8, 10a, 10b, 10c, 10d, 11a, 11b, 11d, 11e, 12a, 12b | yes | no |
| 2b, 7, 8b, 8c, 11c, 13, 13b, 14 | no | no |

## Variables
```
# local machine
cd <repo root>; export PYTHONPATH=src
PY=<venvs>/.venv-clip/bin/python            # pandas 1.0.1
PYE=<venvs>/.venv-etude/bin/python          # pandas 2.0.3; use it for the recount (stage 10c)
PYC=<venvs>/.venv-convert/bin/python        # stage 1
CLIP_DATA=<CLIP data folder>                # holds splits/ and the PhysioNet release
D=$CLIP_DATA/physionet.org/files/mimic-iii-clinical-action/1.0.0      # PhysioNet release
export CLIP_MODEL_DIR=<released model folder>     # stage 8b
export CLIPMED_CLIP_DIR=<authors' checkout>       # tests only; needed when external/clip is missing
export CLIPMED_TRAIN_DIR=work                     # stage 7
# GPU cluster: copy src to <src>; the authors' code is external/clip
export PYTHONPATH=<src>:<repo root>/external/clip/sentclf
```
`<...>` marks a path you supply. The three venvs sit together in one folder outside the repo, `<venvs>`, which `scripts/smoke.sh` reads as `CLIP_BASELINE`. `.venv-convert` has no `tokenizers` package and `.venv-clip` has one (`env/requirements-*.txt`); stage 1 needs `.venv-convert`.

## Stages

### 1a. Split check, no blank token
Checks the split of the MIMIC-IV notes in `~/data/mimic4/discharge.csv.gz` without a blank token, in `.venv-convert`.
```
$PYC -m clipmed data check-split ~/data/mimic4/discharge.csv.gz $D/code/data 100 1337
```
Saved: `numbers/check_mimic4_split_2026-11-14.txt`

### 1b. Build MIMIC-IV rows
Samples 1,000 notes with seed 1337 and builds the sentence rows in `~/data/mimic4`, blanks replaced by `redacted`, in `.venv-convert`.
```
$PYC -m clipmed data build-rows ~/data/mimic4/discharge.csv.gz $D/code/data ~/data/mimic4 1000 1337 redacted
```

### 2a. Tokenize rows
Tokenizes the sentence rows from 1b into `~/data/mimic4/rows_tok.csv`.
```
$PY -m clipmed data tokenize-rows ~/data/mimic4/rows_sample.csv ~/data/mimic4/rows_tok.csv
```

### 2b. Ids file for the MIMIC-IV rows
Writes ids 0 to 999, one per line.
```
seq 0 999 > ~/data/mimic4/ids.csv
```

### 3. Score the MIMIC-IV rows with control seed 1337
Predicts on the MIMIC-IV rows on the GPU cluster with the control model converted in stage 8; no `--split-name` is passed, so the files are named `val_*`.
```
python -m clipmed predict split --clip-dir external/clip --model-dir ~/models/ctrl_1337 --thresholds <ctrl_1337 run folder>/label_threshs.npy --sentence-csv ~/data/mimic4/rows_tok.csv --ids-csv ~/data/mimic4/ids.csv --out-dir ~/results/mimic4_ctrl_1337 --device cuda
```

### 4a. Select candidate rows, nine patterns
Keeps the rows that match the nine patterns and prints the counts.
```
$PY -m clipmed selection filter ~/data/mimic4/rows_sample.csv ~/data/mimic4/candidates.csv
```

### 4b. Band counts
Prints the table of candidate rows per probability band, from the stage 3 predictions csv.
```
$PY -m clipmed selection bands <mimic4_ctrl_1337 predictions csv> ~/data/mimic4/candidates.csv
```

### 5a. Label sheet and its key
Builds the 550-row label sheet and its key from the stage 3 predictions csv.
```
$PY -m clipmed labeling sheet <mimic4_ctrl_1337 predictions csv> ~/data/mimic4/rows_sample.csv ~/data/mimic4/candidates.csv <sheet folder>
```

### 5b. Hand labeling, repair, review list
After you label the sheet by hand, repairs ids damaged by Excel and lists rows for review.
```
$PY -m clipmed labeling rebuild-sheet <sheet> <key> ~/data/mimic4/rows_sample.csv <out sheet>
$PY -m clipmed labeling review-rows <sheet>
```

### 5c. Calibration sheet and its score
Builds a calibration sheet from the CLIP `splits/train.csv`, then scores your labels on it against CLIP gold.
```
$PY -m clipmed labeling calib-sheet <splits/train.csv> <calib folder>
$PY -m clipmed labeling compare-calib <calib sheet> <calib key>
```
Saved: `numbers/calibration_note.txt` (`labeled 48 | unsure 10 | vs CLIP gold: TP 20 FP 6 FN 5 TN 17`)

### 6a. Added training rows, arm A
Builds the 1,170 added rows (245 + 925) from the cleaned label sheet and merges them into the CLIP training file; copy the merged `train_treat_A.csv` to the GPU cluster as `~/data/treat/train.csv`.
```
$PY -m clipmed labeling train-extra <label folder>/label_sheet_clean_A_frozen.csv ~/data/mimic4/rows_tok.csv <splits/train.csv> ~/data/mimic4/train_extra.csv ~/data/mimic4/train_treat_A.csv
```

### 6b. Added training rows, arm B
Builds the 1,377 added rows (287 + 1,090) for arm B the same way; copy the merged `train_treat_B.csv` to the GPU cluster as `~/data/treatB/train.csv`.
```
$PY -m clipmed labeling train-extra <label folder>/label_sheet_clean_B.csv ~/data/mimic4/rows_tok.csv <splits/train.csv> ~/data/mimic4/train_extra_B.csv ~/data/mimic4/train_treat_B.csv
```

### 6c. Validation and test file next to each new training file
On the GPU cluster, links `val.csv` and `test.csv` in `~/data/treat` and `~/data/treatB` to `splits/val.csv`; `test.csv` is read and never used.
```
ln -sf $CLIP_DATA/splits/val.csv ~/data/treat/val.csv
ln -sf $CLIP_DATA/splits/val.csv ~/data/treat/test.csv
ln -sf $CLIP_DATA/splits/val.csv ~/data/treatB/val.csv
ln -sf $CLIP_DATA/splits/val.csv ~/data/treatB/test.csv
```
Note: The links were checked in the cluster shell history and by a listing; all four point to splits/val.csv.

### 7. Make the training scripts (once)
Copies the authors' `sentclf/bert.py` once per arm and applies the edits in `scripts/make_train_scripts.py`, writing `work/train_control.py` and `work/train_treat.py` on the GPU cluster or the local machine; `external/` is not changed.
```
python scripts/make_train_scripts.py work
export CLIPMED_TRAIN_DIR=work      # or pass --train-dir work to stages 7a and 7b
```

### 7a. Train control, seeds 1337-1341
Trains the control model on the GPU cluster once per seed, in `~/runs/ctrl_$SEED`.
```
python -m clipmed training control $CLIP_DATA/splits/train.csv clinicalbert_disch --n_context_sentences 2 --criterion auc_macro --seed $SEED --base_model_dir ~/models/Bio_Discharge_Summary_BERT
```

### 7b. Train arm A
Trains arm A on the GPU cluster once per seed, in `~/runs/treat_$SEED`.
```
python -m clipmed training treat $HOME/data/treat/train.csv clinicalbert_disch --n_context_sentences 2 --criterion auc_macro --seed $SEED --base_model_dir ~/models/Bio_Discharge_Summary_BERT
```

### 7c. Train arm B
Runs the 7b command on the GPU cluster with `$HOME/data/treatB/train.csv`, once per seed, in `~/runs/treatB_$SEED`.

### 8. Convert the best checkpoint of each of the 15 runs
On the GPU cluster, from the repo root, converts `model_best_auc_macro.pth` of each run into `~/models/<arm>_$s`.
```
RUN=$(ls -d ~/runs/<arm>_$s/results/*/*/models/*/ | head -1); RUN=${RUN%/}; python -m clipmed training convert ~/models/Bio_Discharge_Summary_BERT $RUN/model_best_auc_macro.pth ~/models/<arm>_$s external/clip
```

### 8b. Released CLIP model
Downloads the released model from the Hugging Face Hub with `uvx` on the local machine and the GPU cluster, then checks with `$PY` that its thresholds equal the file in the authors' repository.
```
# local machine
uvx --from huggingface_hub hf download jamesmullenbach/CLIP_DNote_BERT_Context --local-dir ~/models/clip_dnote_hf
uvx --from huggingface_hub hf download jamesmullenbach/CLIP_TTP_BERT_Context_250k --local-dir ~/models/clip_ttp_250k_hf
# GPU cluster
uvx --from huggingface_hub hf download jamesmullenbach/CLIP_DNote_BERT_Context --local-dir $CLIP_MODEL_DIR
# check
$PY -c "import os, numpy as np; a = np.load(os.path.join(os.environ['CLIP_MODEL_DIR'], 'label_threshs.npy')); b = np.load('external/clip/clip_dnote_label_threshs.npy'); print(np.array_equal(a, b))"      # expect True
```
Note: Hub revision 035ae24; its label_threshs.npy equals external/clip/clip_dnote_label_threshs.npy (sha256 a3457519...). Set CLIP_MODEL_DIR to the download folder.

### 8c. Dummy run of the released model
Scores the authors' 7-row dummy file with the released model from 8b and prints one line per row.
```
$PY -m clipmed predict dummy --clip-dir external/clip --model-dir $CLIP_MODEL_DIR --thresholds external/clip/clip_dnote_label_threshs.npy --data external/clip/dummy_test_data.csv
```
Saved: `numbers/golden_dnote_dummy.txt` (checked by `tests/golden/test_baseline_golden.py`)

### 9a. Predict validation, 15 models
Predicts on the validation split with each model on the GPU cluster.
```
python -m clipmed predict split --clip-dir external/clip --model-dir ~/models/<run> --thresholds $RUN/label_threshs.npy --sentence-csv $D/sentence_level.csv --ids-csv $D/val_ids.csv --out-dir ~/results/<run>_val --device cuda
```

### 9b. Predict test, 15 models and the released model
Predicts on the test split on the GPU cluster; no `--split-name` is passed, so the files are named `val_predictions.csv` in the test folders too, and keeping it that way reproduces the folder contents.
```
same as 9a with --ids-csv $D/test_ids.csv --out-dir ~/results/<run>_test
released model: --model-dir $CLIP_MODEL_DIR --thresholds external/clip/clip_dnote_label_threshs.npy --out-dir ~/results/clip_test_dnote
```
Note: One cluster job per model, all completed.

### 10a. ETUDE export, per run
Converts a run's predictions into ETUDE input in `~/results/etude_<run>`.
```
$PY -m clipmed scoring export --predictions ~/results/<run>/*predictions*.csv --out-dir ~/results/etude_<run>
```

### 10b. ETUDE scoring, per run
Scores the export from 10a with ETUDE (`external/etude-engine`) in `.venv-etude`, writing `scores.tsv` for 10c.
```
$PYE external/etude-engine/etude.py \
  --reference-input ~/results/etude_<run>/reference --reference-config configs/clip_sentence_attributes.conf \
  --test-input ~/results/etude_<run>/system --test-config configs/clip_sentence_attributes.conf \
  --heed-whitespace --score-attributes --by-attribute -m TP FP TN FN Precision Recall F1 \
  --csv-out ~/results/etude_<run>/scores.tsv
```
Note: All scoring runs used this command, with each run's folder in place of <run>. The runs were made in an earlier working folder with config/clip_sentence_attributes.conf (identical to configs/ today) and scripts/export_etude.py --mode union; clipmed scoring export produces the same XML. The flags match step 4 of scripts/smoke.sh.

### 10c. Recount against ETUDE, per run
Recounts TP/FP/FN/TN directly from the predictions and compares them with ETUDE's table, in **`.venv-etude`**.
```
$PYE -m clipmed scoring recount --predictions ~/results/<run>/*predictions*.csv --etude-tsv ~/results/etude_<run>/scores.tsv
```
Saved: `numbers/etude_recount_test.txt`, `numbers/etude_recount_val.txt`
Note: pandas 1.0.1 (`.venv-clip`) and 2.0.3 (`.venv-etude`) parse some F1 cells of `scores.tsv` to floats that differ in the last bit, so in `.venv-clip` the macro F1 line of the 3 affected runs differs from the saved pandas 2.0.3 values by 1e-16 to 2e-16; counts and the micro line do not depend on the venv.

### 10d. Label follow-through, per run
Checks that the input labels equal the `gold_*` columns of the predictions and the attributes of the ETUDE XML from 10a, ending in `SMOKE CHECK OK`.
```
$PY -m clipmed scoring follow-labels --input-csv $D/sentence_level.csv --predictions ~/results/<run>/*predictions*.csv --etude-dir ~/results/etude_<run>
```
Saved: `numbers/smoke_test_2026-10-27.txt` (smoke test only)

### 11a. Bootstrap on test
Bootstraps the test results in the folders under `~/results`.
```
$PY -m clipmed stats bootstrap ~/results
```
Saved: `numbers/bootstrap_output.txt` (53 lines)

### 11b. Changed predictions, control against A and B
Counts changed predictions of arm A (and B) against the control, on test and validation.
```
$PY -m clipmed stats changes --control ~/results/ctrl_*_test/*predictions*.csv --arm ~/results/treat_1*_test/*predictions*.csv --name A
```
B: `treatB_*`; validation: `_val`.
Saved: `numbers/analyze_changes_test_A.txt`, `_test_B.txt`, `_val_A.txt`, `_val_B.txt`

### 11c. Results table
Builds the results table from `numbers/bootstrap_output.txt` and `numbers/etude_recount_val.txt` only.
```
$PY -m clipmed report results-table --bootstrap numbers/bootstrap_output.txt --val-recount numbers/etude_recount_val.txt
```

### 11d. Count table for the bootstrap
Writes the per-note TP/FP/FN counts of every test run, with no text and no note ids, which `stats bootstrap --from-counts` reads in place of `~/results`.
```
$PY -m clipmed stats export-counts ~/results numbers/per_note_counts_test.csv
```
Saved: `numbers/per_note_counts_test.csv`

### 11e. Vote table for the changed predictions
Writes how many control, A and B seeds predict each row, with the gold label, counts only (no ids, no text), which `stats changes --from-votes` reads in place of the prediction files.
```
$PY -m clipmed stats export-votes --control ~/results/ctrl_*_test/*predictions*.csv --arm-a ~/results/treat_1*_test/*predictions*.csv --arm-b ~/results/treatB_*_test/*predictions*.csv --out numbers/change_votes_test.csv
```
Validation: `_val` and `numbers/change_votes_val.csv`.
Saved: `numbers/change_votes_test.csv`, `numbers/change_votes_val.csv`

### 12a. Diagnostics in the package
Prints three diagnostics from the CLIP train and validation prediction files and `$D`: the pattern rules table, the threshold cost, the row statistics.
```
$PY -m clipmed diagnostics rules ~/results/clip_train_dnote/train_predictions.csv
$PY -m clipmed diagnostics threshold-cost --predictions ~/results/clip_val_dnote/val_predictions.csv
$PY -m clipmed diagnostics row-stats $D
```
Saved: `numbers/regex_eval_train_2026-11-13.txt`, `numbers/threshold_cost_val_2026-11-13.txt` (the first line of each holds the input path)

### 12b. Diagnostics not in the package
Seven early analyses have no command in the `clipmed` package: `build_stage1`, `diag_abd`, `check_note_overlap`, `diag_stage2`, `regenerate_rows`, `check_regeneration`, `train_stats`. The scripts are archived in `archive/diagnostics/`, with `check_authors_dummy.py`; the test suite does not cover them. They ran on validation and training data; the single test-set execution is recorded in stage 9b. `check_note_overlap` also compares MIMIC-IV notes with CLIP test notes by text. The error-analysis checks made after Milestone 4 (rules and cues, adjacency, 62-row taxonomy) were run with local validation analysis scripts that are not in this repo. Their outputs are not in this repo.

### 13. Tests
Runs the test suite on synthetic data.
```
PYTHONDONTWRITEBYTECODE=1 $PY -m pytest -q -rs
```
Note: With `external/clip` present, 346 passed and 1 skipped (`test_baseline_golden.py`, needs `CLIP_MODEL_DIR`); with `CLIP_MODEL_DIR` set, 347 passed. Tests that need the authors' code skip when `external/clip` is missing, unless `CLIPMED_CLIP_DIR` points at a checkout of asappresearch/clip.

### 13b. Coverage
Measures test coverage into`coverage.txt` (1,511 statements, 557 missed, 63% total). `.venv-clip` has no coverage, so the command links the copy from `.venv-etude` (coverage 7.6.1, same Python 3.8.20) on `PYTHONPATH` for this run; neither venv changes.
```
T=$(mktemp -d); ln -s $(dirname $PYE)/../lib/python3.8/site-packages/coverage $T/coverage; export COVERAGE_FILE=$T/.coverage
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:$T $PY -m coverage run --source=src/clipmed -m pytest -q -rs
PYTHONPATH=$T $PY -m coverage report -m > coverage.txt
```
Note: Commands that tests start as subprocesses are not counted, so `cli.py`, `training/run.py` and `training/convert.py` read 0%.

### 14. Model-backed smoke test
Runs `tests/fixtures/smoke_input.csv`, a small made-up input with no real notes, through prediction, ETUDE export, ETUDE scoring, recount and label follow-through with the released model (`$CLIP_MODEL_DIR`), using `.venv-clip` and `.venv-etude`, with outputs in a new temp folder (or `$OUT`).
```
bash scripts/smoke.sh tests/fixtures/smoke_input.csv
```
Saved: `numbers/smoke_test_2026-10-27.txt`

## Transfers between the local machine and the GPU cluster
Files were copied with `rsync` and `scp`, in these forms:
```
rsync -av <files> <user>@<cluster>:<cluster folder>/
scp ~/data/mimic4/train_treat_A.csv <user>@<cluster>:data/treat/train.csv
scp <user>@<cluster>:results/<run>/val_predictions.csv ~/results/<run>/
```
