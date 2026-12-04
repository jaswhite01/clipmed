"""Counts and P / R / F1 when the Medication threshold is lowered. Descriptive only."""
import argparse

import pandas as pd

from clipmed.common.metrics import prf_nan


def find_col(cols, prefix):
    """The one column that starts with the prefix and names Medication (case ignored)."""
    hits = [c for c in cols if c.lower().startswith(prefix) and "medication" in c.lower()]
    if len(hits) != 1:
        raise SystemExit(f"could not find a unique {prefix}*Medication column; columns are: {list(cols)}")
    return hits[0]


def band_edges(threshold, lower):
    return sorted({0.0, *lower, threshold})


def band_counts(gold, prob, edges):
    """[(lo, hi, gold positives, gold negatives)] per band [lo, hi); the first band has no lower bound."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inb = (prob >= lo) & (prob < hi) if lo > 0 else (prob < hi)
        out.append((lo, hi, int((gold & inb).sum()), int((~gold & inb).sum())))
    return out


def at_threshold(gold, prob, t):
    """(tp, fp, fn) with prediction = prob > t."""
    pred = prob > t
    return int((gold & pred).sum()), int((~gold & pred).sum()), int((gold & ~pred).sum())


def report_lines(d, threshold, lower):
    """The printed text, piece by piece (a missing column stops before the first line)."""
    gold, prob = d[find_col(d.columns, "gold")] == 1, d[find_col(d.columns, "prob")]
    t0 = threshold
    yield f"rows {len(d)}, gold Medication {int(gold.sum())}, operating threshold {t0} (prediction = prob > threshold)"

    yield "\nBAND (prob)           gold positives (current misses)   gold negatives (would become FP)"
    for lo, hi, pos, neg in band_counts(gold, prob, band_edges(t0, lower)):
        yield f"[{lo:.2f}, {hi:.2f})   {pos:>10}   {neg:>10}"

    yield "\nTHRESHOLD   TP    FP    FN   precision recall  F1     (change in TP / FP vs operating)"
    base = None
    for t in [t0] + sorted(lower, reverse=True):
        tp, fp, fn = at_threshold(gold, prob, t)
        p, r, f = prf_nan(tp, fp, fn)
        base = base or (tp, fp)
        yield f"{t:<10.2f} {tp:>5} {fp:>5} {fn:>5}   {p:.3f}     {r:.3f}   {f:.3f}   +{tp - base[0]} / +{fp - base[1]}"
    yield "\nValidation numbers; for diagnosis only. Choosing a threshold on the test set is not allowed."


def main(argv=None):
    ap = argparse.ArgumentParser(prog="clipmed diagnostics threshold-cost", description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--threshold", type=float, default=0.24)
    ap.add_argument("--lower", type=float, nargs="+", default=[0.18, 0.12, 0.06])
    a = ap.parse_args(argv)
    d = pd.read_csv(a.predictions)
    for line in report_lines(d, a.threshold, a.lower):
        print(line)
