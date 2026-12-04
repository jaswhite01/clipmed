"""Rows per probability band: predicted Medication and pattern hits. stdlib only."""
import csv
import sys

from clipmed.common.io import raise_csv_field_limit

EDGES = [0.0, 0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.0001]


def band_index(p, edges=EDGES):
    """Index i with edges[i] <= p < edges[i + 1]; None when p is outside every band."""
    for i in range(len(edges) - 1):
        if edges[i] <= p < edges[i + 1]:
            return i
    return None


def read_hit_keys(path):
    hit = set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hit.add((r["doc_id"], r["sent_index"]))
    return hit


def count_bands(pred_rows, hit_keys, edges=EDGES):
    """(one dict rows / pred / pat per band, number of rows read). A row outside every band
    is counted in the total only."""
    bands = [dict(rows=0, pred=0, pat=0) for _ in edges[:-1]]
    rows = 0
    for r in pred_rows:
        p = float(r["prob_medication"])
        rows += 1
        i = band_index(p, edges)
        if i is not None:
            bands[i]["rows"] += 1
            bands[i]["pred"] += float(r["pred_medication"]) >= 0.5
            bands[i]["pat"] += (r["doc_id"], r["sent_index"]) in hit_keys
    return bands, rows


def report_lines(bands, rows, edges=EDGES):
    lines = ["rows %s" % rows, "%-13s %8s %8s %12s" % ("prob band", "rows", "pred=1", "pattern hit")]
    for i, b in enumerate(bands):
        lines.append("%.2f-%-7.2f %8d %8d %12d" % (edges[i], min(edges[i + 1], 1.0), b["rows"], b["pred"], b["pat"]))
    return lines


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 2:
        print("usage: clipmed selection bands <predictions> <candidates>", file=sys.stderr)
        return 2
    pred_path, cand_path = argv[0], argv[1]
    raise_csv_field_limit()
    hit = read_hit_keys(cand_path)
    with open(pred_path, newline="", encoding="utf-8") as f:
        bands, rows = count_bands(csv.DictReader(f), hit)
    for line in report_lines(bands, rows):
        print(line)
