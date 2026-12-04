# clipmed

This project asks whether adding a small set of hand-labeled MIMIC-IV sentences, with their context sentences, to CLIP's training data improves the Medication label. It trains a control arm and two treatment arms (A and B) with seeds 1337–1341, uses the released CLIP model as a reference, scores every model with ETUDE, and compares the arms with a paired note-level bootstrap.

## What you can reproduce

There are three levels, depending on what data and hardware you have. `docs/RUN_ORDER.md` has the exact command for every stage.

**(a) No restricted data.** Run the test suite (stage 13) and rebuild the results table from the saved files in `numbers/` (stage 11c):

```
PYTHONDONTWRITEBYTECODE=1 $PY -m pytest -q -rs
$PY -m clipmed report results-table --bootstrap numbers/bootstrap_output.txt --val-recount numbers/etude_recount_val.txt
```

With `CLIP_MODEL_DIR` set to the released model, the suite gives 347 passed, 0 skipped. Without it, 346 passed and 1 skipped (`tests/golden/test_baseline_golden.py`).

**(b) PhysioNet credentialed access, no GPU.** With MIMIC-III, MIMIC-IV-Note and CLIP v1.0.0 you can run data preparation, the label sheet, ETUDE scoring and the bootstrap. These are the stages marked "restricted data: yes, GPU: no" in the table at the top of `docs/RUN_ORDER.md`.

**(c) Full GPU retraining.** Retraining all 15 models (stages 7–9) should give results close to the paper, within the across-seed standard deviation of test Medication F1, which is 0.017–0.023 depending on the arm.

## Settings

| Setting | Value | Where it is set |
|---|---|---|
| Epochs | at most 5, early-stopping patience 3 | `--max_epochs` and `--patience` defaults in `external/clip/sentclf/bert.py`; not overridden in `docs/RUN_ORDER.md` stages 7a/7b |
| Learning rate | 5e-5 | `--lr` default in `external/clip/sentclf/bert.py`; not overridden |
| Batch size / gradient accumulation | 8 / 4 (32 sentences per update) | `--batch_size` and `--gradient_accumulation_steps` defaults in `external/clip/sentclf/bert.py`; not overridden |
| Context window | 2 sentences on each side | `--n_context_sentences 2`, `docs/RUN_ORDER.md` stages 7a/7b |
| Checkpoint selection | best validation macro AUC | `--criterion auc_macro`, `docs/RUN_ORDER.md` stages 7a/7b; `model_best_auc_macro.pth` in stage 8 |
| Seeds | 1337, 1338, 1339, 1340, 1341 | `SEEDS` in `src/clipmed/stats/bootstrap.py`; `--seed $SEED` in `docs/RUN_ORDER.md` stage 7a |
| Thresholding rule | per label, best validation F1 on the grid 0.01–0.99, chosen with `>=`, applied with `>` | `balance_each_label` in `external/clip/sentclf/multilabel_eval.py` and `threshold_metrics` in `external/clip/sentclf/binary_eval.py` (choose); `apply_thresholds` in `src/clipmed/prediction/predict.py` (apply) |
| Bootstrap | 10,000 resamples of notes, seed 1337, 95% percentile CI | `N_BOOT`, `RNG_SEED` in `src/clipmed/stats/bootstrap.py`; `docs/RUN_ORDER.md` stage 11a |
| ETUDE matching flags | `--heed-whitespace --score-attributes --by-attribute -m TP FP TN FN Precision Recall F1` | `docs/RUN_ORDER.md` stage 10b (same as step 4 of `scripts/smoke.sh`); config `configs/clip_sentence_attributes.conf` |

## Setup

```
git clone --recurse-submodules <repo url>
```

Third-party code is pinned as git submodules:

- CLIP (https://github.com/asappresearch/clip) in external/clip, commit 405cad9. The repository has no license file. The CLIP data is under the PhysioNet Credentialed Health Data License.
- ETUDE (https://github.com/MUSC-TBIC/etude-engine) in `external/etude-engine`, commit `f310809`. It is run as a subprocess.

The training scripts are generated, not stored. `scripts/make_train_scripts.py` copies `external/clip/sentclf/bert.py` and applies find-and-replace edits to write `train_control.py` and `train_treat.py` into `work/`. The submodule is not changed.

```
python scripts/make_train_scripts.py work
export CLIPMED_TRAIN_DIR=work
```

Python 3.8, with three environments because the pieces need library versions that don't fit together:

| environment | used for | requirements |
|---|---|---|
| `.venv-clip` | training, prediction, statistics, tests (torch 1.6.0, transformers 4.0, pandas 1.0) | `env/requirements-clip.txt` |
| `.venv-etude` | ETUDE scoring and the recount (pandas 2.0, lxml) | `env/requirements-etude.txt` |
| `.venv-convert` | building MIMIC-IV rows with CLIP's sentence splitter | `env/requirements-convert.txt` |

- `.venv-convert` must not have the Hugging Face `tokenizers` package. CLIP's data code has a module with the same name, and the row-building command stops if both are present.
- Run `scoring recount` in `.venv-etude`. Its macro F1 line can differ in the last digit under pandas 1.0, and the saved output matches pandas 2.0.

The package is not installed. Run everything from the repo root:

```
export PYTHONPATH=src
python -m clipmed          # lists every command
```

## Layout

```
archive/diagnostics/  early diagnostic scripts, not part of the package
configs/              ETUDE config
docs/                 RUN_ORDER.md: one command per pipeline stage
env/                  requirements for the three environments
external/             CLIP and ETUDE submodules
numbers/              saved counts, scores, and a dummy-run golden output
scripts/              make_train_scripts.py, smoke.sh
src/clipmed/          the package (data, selection, labeling, training, prediction, scoring, stats, report, diagnostics)
tests/                unit, golden, characterization and smoke tests on synthetic data
coverage.txt          test coverage (docs/RUN_ORDER.md stage 13b)
pytest.ini            pytest settings
```

No MIMIC or CLIP data is in this repo. Access is through PhysioNet (https://physionet.org) under its data use agreement.

## Limits

- `archive/diagnostics/` holds seven standalone Milestone 3 diagnostic scripts plus `check_authors_dummy.py`; they are outside the package and the test suite. The error analyses on validation data done after Milestone 4 were run with scripts that are not in this repo. 
- Thresholds are chosen with `>=` and applied with `>`, so a probability exactly equal to a threshold counts as positive during selection but negative during prediction. 
- CLIP's loader takes context sentences by table position, so it can read across a note boundary. 
- The models were trained before the package was restructured and were not retrained
