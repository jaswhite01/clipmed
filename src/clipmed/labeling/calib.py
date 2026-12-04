"""Build the calibration sheet from CLIP training rows and score it against the CLIP gold labels. stdlib only."""
import ast
import csv
import random
import re
import sys
from pathlib import Path

from clipmed.common.io import raise_csv_field_limit
from clipmed.common.labels import MED_LABEL
from clipmed.common.rowids import guard

MEDLIKE = re.compile(r"\b(?:mg|mcg|tablets?|capsules?|start|started|stop|stopped|hold|held|dose|doses|continue|medications?|taper|resume|restart)\b", re.I)
SHEET_HEADER = ["row_id", "left2", "left1", "FOCUS", "right1", "right2", "medication", "unsure", "sub_intent", "notes"]
KEY_HEADER = ["row_id", "gold"]


def read_train(path):
    """({(doc, ix): sentence}, {(doc, ix): has Medication label}) from a CLIP training file; the label test is a substring test on the cell."""
    text, gold = {}, {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = (int(r["doc_id"]), int(r["sent_index"]))
            text[k] = " ".join(str(t) for t in ast.literal_eval(r["sentence"]))
            gold[k] = MED_LABEL in r["labels"]
    return text, gold


def pools(text, gold, medlike=MEDLIKE):
    """(sorted keys with gold Medication, sorted keys without it whose text has a medication-like word)."""
    pos = sorted(k for k in text if gold[k])
    neg = sorted(k for k in text if not gold[k] and medlike.search(text[k]))
    return pos, neg


def draw_from_pools(pos, neg, n_each=30, seed_sample=1337, seed_shuffle=1338):
    """n_each from each pool with one generator (positives first), then shuffled with a second; ValueError if a pool is smaller."""
    rng = random.Random(seed_sample)
    chosen = rng.sample(pos, n_each) + rng.sample(neg, n_each)
    random.Random(seed_shuffle).shuffle(chosen)
    return chosen


def draw_calibration(text, gold, medlike=MEDLIKE, n_each=30, seed_sample=1337, seed_shuffle=1338):
    pos, neg = pools(text, gold, medlike)
    return draw_from_pools(pos, neg, n_each, seed_sample, seed_shuffle)


def context(text, d, i):
    """Sentence at (d, i); "<DOC_START>" when i < 0, "<DOC_END>" for any other missing index."""
    return text.get((d, i), "<DOC_START>" if i < 0 else "<DOC_END>")


def write_calib(out_dir, chosen, text, gold):
    """calib_sheet.csv (utf-8-sig, no gold column) and calib_key.csv (row_id, gold)."""
    out = Path(out_dir)
    with open(out / "calib_sheet.csv", "w", newline="", encoding="utf-8-sig") as fs, \
         open(out / "calib_key.csv", "w", newline="", encoding="utf-8") as fk:
        ws, wk = csv.writer(fs), csv.writer(fk)
        ws.writerow(SHEET_HEADER)
        wk.writerow(KEY_HEADER)
        for n, (d, i) in enumerate(chosen, start=1):
            ws.writerow(["c%d" % n, guard(context(text, d, i - 2)), guard(context(text, d, i - 1)), guard(text[(d, i)]),
                         guard(context(text, d, i + 1)), guard(context(text, d, i + 2)), "", "", "", ""])
            wk.writerow(["c%d" % n, int(gold[(d, i)])])


def score_sheet(sheet_rows, gold):
    """(tp, fp, fn, tn, unsure). Unsure counts only for "1" / "1.0" and wins over the label;
    a row with neither is skipped. gold: {row_id: 0 or 1}; an unknown row_id raises KeyError."""
    tp = fp = fn = tn = unsure = 0
    for r in sheet_rows:
        rid, m, u = r["row_id"].strip(), r["medication"].strip(), r["unsure"].strip()
        if u in ("1", "1.0"):
            unsure += 1
        elif m in ("0", "0.0", "1", "1.0"):
            yes, g = float(m) >= 0.5, gold[rid]
            tp += yes and g; fp += yes and not g; fn += (not yes) and g; tn += (not yes) and not g
    return tp, fp, fn, tn, unsure


def observed_expected(tp, fp, fn, tn):
    """(observed agreement, agreement expected by chance). ZeroDivisionError when nothing is labeled."""
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return po, pe


def agreement(tp, fp, fn, tn):
    """(agreement, Cohen's kappa, precision, recall); precision and recall denominators are floored at 1."""
    po, pe = observed_expected(tp, fp, fn, tn)
    return po, (po - pe) / (1 - pe), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def read_key(path):
    return {r["row_id"]: int(r["gold"]) for r in csv.DictReader(open(path, newline="", encoding="utf-8"))}


def main_sheet(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 2:
        print("usage: clipmed labeling calib-sheet <train.csv> <out_dir>", file=sys.stderr)
        return 2
    train_path, out = argv[0], Path(argv[1]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    raise_csv_field_limit()
    text, gold = read_train(train_path)
    pos, neg = pools(text, gold)
    chosen = draw_from_pools(pos, neg)
    write_calib(out, chosen, text, gold)
    print("positives available %d | medication-like negatives available %d | wrote %d rows" % (len(pos), len(neg), len(chosen)))


def main_compare(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 2:
        print("usage: clipmed labeling compare-calib <sheet> <key>", file=sys.stderr)
        return 2
    sheet, key = argv[0], argv[1]
    gold = read_key(key)
    tp, fp, fn, tn, unsure = score_sheet(csv.DictReader(open(sheet, newline="", encoding="utf-8-sig")), gold)
    n = tp + fp + fn + tn
    po, pe = observed_expected(tp, fp, fn, tn)
    print("labeled %d | unsure %d | vs CLIP gold: TP %d FP %d FN %d TN %d" % (n, unsure, tp, fp, fn, tn))
    print("agreement %.3f | kappa %.3f | precision %.3f | recall %.3f" % (
        po, (po - pe) / (1 - pe), tp / max(tp + fp, 1), tp / max(tp + fn, 1)))
