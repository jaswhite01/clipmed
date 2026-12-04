"""Build the labeled and context rows added to the training file for arm A or B. stdlib only."""
import csv
import sys

from clipmed.common.io import raise_csv_field_limit
from clipmed.common.labels import MARK_MEDONLY, MARK_UNLABELED, MED_LABEL, OFFSET
from clipmed.common.rowids import parse_row_id

CONTEXT_OFFSETS = (-2, -1, 1, 2)
EXTRA_HEADER = ["doc_id", "sent_index", "sentence", "labels"]


def read_sheet_labels(rows):
    """({(doc, ix): 0 or 1}, n_unsure, n_blank) from sheet rows. Unsure is only "1" or "1.0" and wins over the label; a later row with the same id replaces an earlier one."""
    labeled, n_unsure, n_blank = {}, 0, 0
    for r in rows:
        m, u = r["medication"].strip(), r["unsure"].strip()
        if u in ("1", "1.0"):
            n_unsure += 1
        elif m in ("0", "0.0", "1", "1.0"):
            labeled[parse_row_id(r["row_id"])] = int(float(m))
        else:
            n_blank += 1
    return labeled, n_unsure, n_blank


def context_keys(labeled, row_keys):
    """The labeled keys plus their neighbors at -2, -1, +1, +2 that exist in row_keys."""
    need = set(labeled)
    for d, i in labeled:
        need.update(k for k in ((d, i + o) for o in CONTEXT_OFFSETS) if k in row_keys)
    return need


def build_extra(labeled, rows):
    """[(doc + OFFSET, ix, sentence, labels cell)] sorted by (doc, ix). rows: {(doc, ix): sentence}.
    A labeled key that is not in rows raises KeyError."""
    extra = []
    for key in sorted(context_keys(labeled, rows)):
        lab = ([MARK_MEDONLY] + ([MED_LABEL] if labeled[key] else [])) if key in labeled else [MARK_UNLABELED]
        extra.append((OFFSET + key[0], key[1], rows[key], repr(lab)))
    return extra


def read_sheet(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return read_sheet_labels(csv.DictReader(f))


def read_rows(path):
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(int(r["doc_id"]), int(r["sent_index"]))] = r["sentence"]
    return rows


def write_extra(path, extra):
    with open(path, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(EXTRA_HEADER)
        w.writerows(extra)


def merge_train(train_path, extra, out_path, on_header=None):
    """Copy the training file and append the extra rows; returns (column names, original row count). on_header gets the column names before any row is written."""
    n_train = 0
    with open(train_path, newline="", encoding="utf-8") as f, open(out_path, "w", newline="", encoding="utf-8") as g:
        rd = csv.DictReader(f)
        wr = csv.DictWriter(g, fieldnames=rd.fieldnames)
        wr.writeheader()
        if on_header:
            on_header(rd.fieldnames)
        for r in rd:
            wr.writerow(r)
            n_train += 1
        for d, i, s, l in extra:
            row = {k: "" for k in rd.fieldnames}
            row.update(doc_id=d, sent_index=i, sentence=s, labels=l)
            wr.writerow(row)
    return rd.fieldnames, n_train


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 5:
        print("usage: clipmed labeling train-extra <sheet> <rows> <train> <out_extra> <out_merged>", file=sys.stderr)
        return 2
    sheet, rows_path, train_path, out_extra, out_merged = argv[0:5]
    raise_csv_field_limit()
    labeled, n_unsure, n_blank = read_sheet(sheet)
    rows = read_rows(rows_path)
    extra = build_extra(labeled, rows)
    write_extra(out_extra, extra)
    _, n_train = merge_train(train_path, extra, out_merged, on_header=lambda names: print("train.csv columns:", names))
    print("labeled yes %d | no %d | unsure skipped %d | not yet labeled %d" % (
        sum(labeled.values()), len(labeled) - sum(labeled.values()), n_unsure, n_blank))
    print("extra rows %d (%d labeled + %d context-only) | train rows %d | merged %d" % (
        len(extra), len(labeled), len(extra) - len(labeled), n_train, n_train + len(extra)))
