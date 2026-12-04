"""Draw the rows to label, repair a sheet Excel has damaged, and list rows to review. stdlib only."""
import csv
import random
import re
import shutil
import sys
from pathlib import Path

from clipmed.common.io import raise_csv_field_limit
from clipmed.common.rowids import decode_excel_row_id, guard

QUOTA = {"A_hit": 125, "A_non": 125, "B_hit": 125, "B_non": 125, "C": 50}
SHEET_FIELDS = ["row_id", "left2", "left1", "FOCUS", "right1", "right2", "medication", "unsure", "sub_intent", "notes"]
KEY_FIELDS = ["row_id", "group", "prob_medication", "pattern_hit"]
REVIEW_PATTERN = re.compile(r"\bsig\b|coumadin|warfarin", re.I)


def assign_group(p, predicted, hit):
    """Sampling group of one scored row, or None. Tested in this order:
    not predicted and p >= 0.05 -> A (near misses); predicted and p < 0.70 -> B (weak positives);
    p >= 0.70 -> C (confident positives). `_hit` / `_non`: a selection pattern matched or not."""
    if not predicted and p >= 0.05:
        return "A_hit" if hit else "A_non"
    elif predicted and p < 0.70:
        return "B_hit" if hit else "B_non"
    elif p >= 0.70:
        return "C"
    return None


def build_pools(pred_rows, hit_keys, quota=QUOTA):
    """({group: [key]}, {key: (group, p, hit)}) from the rows of a predictions file."""
    pools = {k: [] for k in quota}
    meta = {}
    for r in pred_rows:
        key = (int(r["doc_id"]), int(r["sent_index"]))
        p, d = float(r["prob_medication"]), float(r["pred_medication"]) >= 0.5
        h = key in hit_keys
        g = assign_group(p, d, h)
        if g is None:
            continue
        pools[g].append(key)
        meta[key] = (g, p, h)
    return pools, meta


def sample_sheet(pools, quota=QUOTA, seed_sample=1337, seed_shuffle=1338):
    """Per group min(quota, pool size) rows from the sorted pool, one generator across groups; the whole list is then shuffled with a second."""
    rng = random.Random(seed_sample)
    chosen = []
    for g, q in quota.items():
        pool = sorted(pools[g])
        chosen += rng.sample(pool, min(q, len(pool)))
    random.Random(seed_shuffle).shuffle(chosen)
    return chosen


def pool_lines(pools, quota=QUOTA):
    return ["%-6s pool %6d  sampled %d" % (g, len(pools[g]), min(q, len(pools[g]))) for g, q in quota.items()]


def context(text, doc, ix):
    """The sentence at (doc, ix); <DOC_START> before the note, <DOC_END> after its end or for a missing index."""
    if (doc, ix) in text:
        return text[(doc, ix)]
    return "<DOC_START>" if ix < 0 else "<DOC_END>"


def read_keys(path):
    keys = set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            keys.add((int(r["doc_id"]), int(r["sent_index"])))
    return keys


def read_text(path):
    text = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            text[(int(r["doc_id"]), int(r["sent_index"]))] = r["sentence"]
    return text


def write_sheet_and_key(out_dir, chosen, text, meta):
    out = Path(out_dir)
    with open(out / "label_sheet.csv", "w", newline="", encoding="utf-8-sig") as fs, \
         open(out / "label_key.csv", "w", newline="", encoding="utf-8") as fk:
        ws, wk = csv.writer(fs), csv.writer(fk)
        ws.writerow(SHEET_FIELDS)
        wk.writerow(KEY_FIELDS)
        for doc, ix in chosen:
            ws.writerow(["%d:%d" % (doc, ix), context(text, doc, ix - 2), context(text, doc, ix - 1), text[(doc, ix)],
                         context(text, doc, ix + 1), context(text, doc, ix + 2), "", "", "", ""])
            g, p, h = meta[(doc, ix)]
            wk.writerow(["%d:%d" % (doc, ix), g, "%.4f" % p, int(h)])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 4:
        print("usage: clipmed labeling sheet <predictions> <rows> <candidates> <out_dir>", file=sys.stderr)
        return 2
    pred_path, rows_path, cand_path = argv[0], argv[1], argv[2]
    out = Path(argv[3]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    raise_csv_field_limit()
    hit = read_keys(cand_path)
    text = read_text(rows_path)
    with open(pred_path, newline="", encoding="utf-8") as f:
        pools, meta = build_pools(csv.DictReader(f), hit)
    chosen = sample_sheet(pools)
    for line in pool_lines(pools):
        print(line)
    write_sheet_and_key(out, chosen, text, meta)
    print("wrote", len(chosen), "rows to", out)


# rebuild

def rebuilt_rows(old, keys, text):
    """(new sheet rows, line numbers of unsafe rows). Row n of the sheet must be row n of the
    key: either its id still decodes to the key's id, or its FOCUS text is still the sentence.
    Ids are rewritten as "doc_ix" (Excel leaves that alone); labels are carried over."""
    unsafe, new = [], []
    for n, (r, (d, i)) in enumerate(zip(old, keys), start=2):        # n = line number in the file
        if not (decode_excel_row_id(r.get("row_id", "")) == (d, i) or r.get("FOCUS", "").strip() == text[(d, i)].strip()):
            unsafe.append(n)
        new.append({"row_id": "%d_%d" % (d, i), "left2": guard(context(text, d, i - 2)), "left1": guard(context(text, d, i - 1)),
                    "FOCUS": guard(text[(d, i)]), "right1": guard(context(text, d, i + 1)), "right2": guard(context(text, d, i + 2)),
                    "medication": r.get("medication", ""), "unsure": r.get("unsure", ""),
                    "sub_intent": r.get("sub_intent", ""), "notes": r.get("notes", "")})
    return new, unsafe


def rebuild_sheet(sheet, key, rows_path, out):
    """Write the repaired sheet and return the summary line. Stops with UNSAFE (nothing written)
    when a row cannot be matched to the key. Overwriting the sheet keeps a .bak copy."""
    with open(sheet, newline="", encoding="utf-8-sig") as f:
        old = list(csv.DictReader(f))
    with open(key, newline="", encoding="utf-8") as f:
        keys = [tuple(int(x) for x in r["row_id"].split(":")) for r in csv.DictReader(f)]
    text = read_text(rows_path)
    assert len(old) == len(keys), "row counts differ: %d vs %d" % (len(old), len(keys))
    new, unsafe = rebuilt_rows(old, keys, text)
    if unsafe:
        sys.exit("UNSAFE rows (line numbers, nothing written): %s" % unsafe)
    if out == sheet:
        shutil.copy(sheet, sheet + ".bak")
    with open(out, "w", newline="", encoding="utf-8-sig") as g:
        w = csv.DictWriter(g, fieldnames=SHEET_FIELDS)
        w.writeheader()
        w.writerows(new)
    return "rows %d | unsafe 0 | medication filled %d | unsure %d | wrote %s" % (
        len(new), sum(1 for x in new if x["medication"].strip()), sum(1 for x in new if x["unsure"].strip() in ("1", "1.0")), out)


def main_rebuild(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 4:
        print("usage: clipmed labeling rebuild-sheet <sheet> <key> <rows> <out>", file=sys.stderr)
        return 2
    sheet, key, rows_path, out = argv[0:4]
    raise_csv_field_limit()
    print(rebuild_sheet(sheet, key, rows_path, out))


# review

def review_rows(sheet_rows):
    """(row ids, how many of them are unsure): rows marked unsure, and rows labeled 0 whose
    focus sentence matches REVIEW_PATTERN."""
    n_unsure, ids = 0, []
    for r in sheet_rows:
        unsure = r["unsure"].strip() in ("1", "1.0")
        zero = r["medication"].strip() in ("0", "0.0")
        if unsure or (zero and REVIEW_PATTERN.search(r["FOCUS"])):
            ids.append(r["row_id"])
            n_unsure += unsure
    return ids, n_unsure


def main_review(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 1:
        print("usage: clipmed labeling review-rows <sheet>", file=sys.stderr)
        return 2
    ids, n_unsure = review_rows(csv.DictReader(open(argv[0], newline="", encoding="utf-8-sig")))
    print("rows to review: %d (of which unsure: %d)" % (len(ids), n_unsure))
    print(ids)
