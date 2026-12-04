"""Coverage of the pattern sets on gold Medication rows, overall and among rows the model misses. stdlib only."""
import csv
import sys

from clipmed.common.io import raise_csv_field_limit
from clipmed.common.patterns import RULE_SETS

SEP = " [SEP] "


def focus_sentence(model_input):
    """Third of the five context parts; None when there are not exactly five."""
    parts = model_input.split(SEP)
    if len(parts) != 5:
        return None
    return parts[2]


def rule_stats(rows):
    """({set: hits, tp, neg_hits, neg_tp}, rows used, gold Medication rows, rows skipped).
    neg_* count only rows the model does not predict (pred_medication below 0.5)."""
    stat = {k: dict(hits=0, tp=0, neg_hits=0, neg_tp=0) for k in RULE_SETS}
    total = gold_total = skipped = 0
    for r in rows:
        focus = focus_sentence(r["model_input"])
        if focus is None:
            skipped += 1
            continue
        gold, pred = float(r["gold_medication"]) >= 0.5, float(r["pred_medication"]) >= 0.5
        total += 1
        gold_total += gold
        for k, fn in RULE_SETS.items():
            if fn(focus):
                st = stat[k]
                st["hits"] += 1
                st["tp"] += gold
                if not pred:
                    st["neg_hits"] += 1
                    st["neg_tp"] += gold
    return stat, total, gold_total, skipped


def report_lines(stat, total, gold_total, skipped):
    lines = ["rows %s | skipped %s | gold Medication %s" % (total, skipped, gold_total),
             "%-14s %7s %8s %8s | %9s %9s %10s %12s" % (
                 "set", "hits", "prec", "recall", "neg_hits", "neg_gold", "neg_prec", "gold/500")]
    for k, st in stat.items():
        prec = st["tp"] / st["hits"] if st["hits"] else 0.0
        rec = st["tp"] / gold_total if gold_total else 0.0
        nprec = st["neg_tp"] / st["neg_hits"] if st["neg_hits"] else 0.0
        lines.append("%-14s %7d %8.3f %8.3f | %9d %9d %10.3f %12.0f" % (
            k, st["hits"], prec, rec, st["neg_hits"], st["neg_tp"], nprec, 500 * nprec))
    return lines


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 1:
        print("usage: clipmed diagnostics rules <predictions csv>", file=sys.stderr)
        return 2
    path = argv[0]
    raise_csv_field_limit()
    with open(path, newline="", encoding="utf-8") as f:
        stat, total, gold_total, skipped = rule_stats(csv.DictReader(f))
    for line in report_lines(stat, total, gold_total, skipped):
        print(line)
