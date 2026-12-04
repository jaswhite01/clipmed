"""Synthetic end-to-end run of the pipeline through the command line (no model, no ETUDE, invented words only).

Checks that what one stage writes the next one reads: column names, row-id formats, the 1,000,000 offset,
folder names. It checks no paper number. The data-rows stage is replaced by files written here.

  rows -> candidates -> bands; scored rows -> label sheet -> (labels, Excel damage) -> rebuilt sheet -> review list
  -> added training rows -> merged training file -> label vectors
  16 test + 15 validation folders -> ETUDE export -> recount -> label check -> bootstrap -> changes -> results table
"""

import csv
import os
import random

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")

import synth
from paths import run_new
from clipmed.common.labels import LABEL_TYPES, MED_LABEL, OFFSET
from clipmed.training.labeler import multilabel_labeler

SEEDS = [1337, 1338, 1339, 1340, 1341]
ARM_PREFIX = ["ctrl", "treat", "treatB"]


def ok(*args, **kw):
    res = run_new(*args, **kw)
    assert res.returncode == 0, "%s\n%s" % (args[:2], res.stderr.decode()[-3000:])
    return res.stdout.decode()


def test_labeling_side(tmp_path):
    rng = random.Random(12)
    keys = [(d, i) for d in range(200, 280) for i in range(30)]      # enough rows to fill every quota
    rows, cand, pred, train = (str(tmp_path / n) for n in ("rows_sample.csv", "candidates.csv", "mimic4_predictions.csv", "train.csv"))
    sentences = {k: synth.sentence(rng) for k in keys}
    cued = [k for k in keys if rng.random() < 0.4]                    # these rows get a pattern word
    for k in cued:
        sentences[k] += " until"
    with open(rows, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "sent_index", "sentence", "tokens"])
        w.writerows([d, i, sentences[d, i], "[]"] for d, i in keys)
    with open(pred, "w", newline="", encoding="utf-8") as f:          # as `predict split` writes it
        w = csv.writer(f)
        w.writerow(["doc_id", "sent_index", "gold_medication", "prob_medication", "pred_medication", "model_input"])
        for d, i in keys:
            p = rng.random()
            w.writerow([d, i, 0, repr(p), int(p > 0.24), ""])
    gold_rows = synth.gold_table(4, 6, seed=3)
    synth.write_sentence_csv(train, gold_rows)                       # the CLIP training file: doc_id, sent_index, sentence, labels

    # candidate rows (selection filter) and the band table
    text = ok("selection", "filter", rows, cand)
    assert text.splitlines()[0] == "rows %d" % len(keys) and ("ANY          %7d " % len(cued)) in text
    got = list(csv.DictReader(open(cand, newline="", encoding="utf-8")))
    assert [(int(r["doc_id"]), int(r["sent_index"])) for r in got] == cued and {r["flags"] for r in got} == {"until"}

    # sheet and key
    out = str(tmp_path / "label")
    text = ok("labeling", "sheet", pred, rows, cand, out)
    assert "wrote 550 rows" in text
    band = ok("selection", "bands", pred, cand).splitlines()           # reads the same two files as the sheet
    assert band[0] == "rows %d" % len(keys) and sum(int(l.split()[3]) for l in band[2:]) == len(cued)
    sheet, key = os.path.join(out, "label_sheet.csv"), os.path.join(out, "label_key.csv")

    # scripted labels, and ids damaged the way Excel does it
    data = list(csv.DictReader(open(sheet, newline="", encoding="utf-8-sig")))
    for k, r in enumerate(data):
        r["medication"], r["unsure"] = (("1", "") if k % 4 == 0 else ("0", "") if k % 4 == 1 else ("", "1") if k % 4 == 2 else ("", ""))
        r["row_id"] = r["row_id"] + ":00"
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

    fixed = str(tmp_path / "label_sheet_fixed.csv")
    assert "rows 550 | unsafe 0 | medication filled 276 | unsure 137" in ok("labeling", "rebuild-sheet", sheet, key, rows, fixed)
    assert ok("labeling", "review-rows", fixed).startswith("rows to review: 137 (of which unsure: 137)")

    # added rows and merged training file (reads the "doc_ix" ids the repair wrote)
    extra, merged = str(tmp_path / "train_extra.csv"), str(tmp_path / "treat_train.csv")
    text = ok("labeling", "train-extra", fixed, rows, train, extra, merged)
    assert "labeled yes 138 | no 138 | unsure skipped 137 | not yet labeled 137" in text
    assert "train.csv columns: ['doc_id', 'sent_index', 'sentence', 'labels']" in text

    # the merged file is what training reads: every labels cell gives a label vector
    merged_rows = list(csv.DictReader(open(merged, newline="", encoding="utf-8")))
    added = [r for r in merged_rows if int(r["doc_id"]) >= OFFSET]
    original = [r for r in merged_rows if int(r["doc_id"]) < OFFSET]
    assert len(original) == len(gold_rows) and len(added) == len(list(csv.reader(open(extra, newline="", encoding="utf-8")))) - 1
    assert {int(r["doc_id"]) - OFFSET for r in added} <= {d for d, _ in keys}
    n_known = 0
    for r in added:
        v = multilabel_labeler(r["labels"])
        assert set(np.delete(v, 2).tolist()) == {-1.0} and v[2] in (-1.0, 0.0, 1.0)
        n_known += v[2] >= 0
    assert n_known == 276
    for r, (_, _, gold) in zip(original, gold_rows):
        assert multilabel_labeler(r["labels"]).tolist() == [float(g) for g in gold]
    assert LABEL_TYPES[2] == MED_LABEL


def test_scoring_and_statistics_side(tmp_path):
    results = str(tmp_path / "results")
    test_folders = ["clip_test_dnote"] + ["%s_%d_test" % (p, s) for p in ARM_PREFIX for s in SEEDS]
    val_folders = ["%s_%d_val" % (p, s) for p in ARM_PREFIX for s in SEEDS]
    gold_rows = synth.write_results_dir(results, test_folders, n_notes=8, rows_per_note=9, gold_seed=21, split="test")
    synth.write_results_dir(results, val_folders, n_notes=7, rows_per_note=9, gold_seed=22, split="val")

    def pred_file(folder):
        return os.path.join(results, folder, folder.rsplit("_", 1)[1].replace("dnote", "test") + "_predictions.csv")

    # ETUDE is replaced by a table of direct counts, written in the format the results table reads
    blocks = []
    for folder in val_folders + ["ctrl_1337_test"]:
        etude = os.path.join(results, "etude_" + folder)
        assert "notes:" in ok("scoring", "export", "--predictions", pred_file(folder), "--out-dir", etude)
        assert sorted(os.listdir(etude)) == ["export_manifest.json", "reference", "system"]
        tsv = os.path.join(etude, "scores.tsv")
        synth.write_etude_tsv(tsv, synth.read_counts(pred_file(folder)))
        text = ok("scoring", "recount", "--predictions", pred_file(folder), "--etude-tsv", tsv)
        assert "ALL MATCH" in text
        med = [l for l in open(tsv, encoding="utf-8").read().splitlines() if l.split("\t")[1:3] == ["Pivot", "Medication"]]
        if folder.endswith("_val"):
            blocks.append("=== %s ===\n%s\n%s" % (folder, med[0], text))

    # labels followed from an input file through predictions into the XML
    inp = str(tmp_path / "input.csv")
    synth.write_input_csv(inp, gold_rows)
    text = ok("scoring", "follow-labels", "--input-csv", inp, "--predictions", pred_file("ctrl_1337_test"),
              "--etude-dir", os.path.join(results, "etude_ctrl_1337_test"))
    assert text.splitlines()[-1] == "SMOKE CHECK OK"

    # bootstrap over the 16 test folders (folder names are the module's constants)
    boot = ok("stats", "bootstrap", results, "--n-boot", "200")
    assert boot.startswith("notes 8 | models 16 | gold positives ") and len(boot.splitlines()) == 53
    counts = str(tmp_path / "counts.csv")
    assert "models 16 | notes 8 | rows 128" in ok("stats", "export-counts", results, counts)
    assert ok("stats", "bootstrap", "--from-counts", counts, "--n-boot", "200") == boot

    # change counts A and B; the vote table gives the same report
    def files(prefix):
        return [pred_file("%s_%d_test" % (prefix, s)) for s in SEEDS]

    votes = str(tmp_path / "votes.csv")
    ok("stats", "export-votes", "--control", *files("ctrl"), "--arm-a", *files("treat"), "--arm-b", *files("treatB"), "--out", votes)
    for name, prefix in (("A", "treat"), ("B", "treatB")):
        direct = ok("stats", "changes", "--control", *files("ctrl"), "--arm", *files(prefix), "--name", name)
        assert len(direct.splitlines()) == 15
        assert ok("stats", "changes", "--from-votes", votes, "--name", name) == direct

    # results table from the two saved reports
    boot_path, val_path = str(tmp_path / "bootstrap_output.txt"), str(tmp_path / "etude_recount_val.txt")
    open(boot_path, "w", encoding="utf-8").write(boot)
    open(val_path, "w", encoding="utf-8").write("".join(blocks))
    table = ok("report", "results-table", "--bootstrap", boot_path, "--val-recount", val_path).splitlines()
    assert len(table) == 2 + 2 + 16 + 1 + 2 + 4
    assert all(l.count("|") == 10 for l in table[2:20] + table[21:])
    model_rows = [l.split("|") for l in table[4:20]]
    assert sum(1 for f in model_rows if f[9].strip()) == 15            # every trained model has a validation F1
