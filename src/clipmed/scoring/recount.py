"""Recount TP / FP / FN per label from the predictions file and compare with ETUDE table."""
import argparse

import pandas as pd

from clipmed.common.labels import ETUDE_ATTR, LABEL_COLS

COUNT_KEYS = ("TP", "FP", "FN")


def read_predictions(path, max_notes=None):
    d = pd.read_csv(path, usecols=["doc_id"] + ["gold_" + l for l in LABEL_COLS] + ["pred_" + l for l in LABEL_COLS])
    if max_notes:
        d = d[d["doc_id"].isin(sorted(d["doc_id"].unique())[:max_notes])]
    return d


def read_etude_pivot(tsv_path):
    """ETUDE's per-attribute rows (ClassType == "Pivot"), indexed by attribute name."""
    e = pd.read_csv(tsv_path, sep="\t")
    return e[e["ClassType"] == "Pivot"].set_index("Class")


def direct_count(d, label):
    g, pr = d["gold_" + label], d["pred_" + label]
    return {"TP": int(((g == 1) & (pr == 1)).sum()), "FP": int(((g == 0) & (pr == 1)).sum()),
            "FN": int(((g == 1) & (pr == 0)).sum())}


def direct_counts(d, labels=LABEL_COLS):
    return {l: direct_count(d, l) for l in labels}


def compare(d, e):
    """(all labels agree, printed lines). A label ETUDE does not report is a difference."""
    ok, lines = True, []
    for l in LABEL_COLS:
        if ETUDE_ATTR[l] not in e.index:
            lines.append("%s Missing in ETUDE output" % l)
            ok = False
            continue
        direct = direct_count(d, l)
        got = {k: int(e.loc[ETUDE_ATTR[l], k]) for k in direct}
        ok &= direct == got
        lines.append("%s %s %s %s" % (l, direct, got, "match" if direct == got else "DIFF"))
    return ok, lines


def label_rows(e):
    """The seven attribute rows in label order (KeyError if one is missing)."""
    return e.loc[[ETUDE_ATTR[l] for l in LABEL_COLS]]


def micro(e):
    tot = label_rows(e)[["TP", "FP", "FN"]].astype(float).sum()
    mp, mr = tot.TP / (tot.TP + tot.FP), tot.TP / (tot.TP + tot.FN)
    return mp, mr, 2 * mp * mr / (mp + mr)


def macro_f1(e):
    """(number of labels with undefined F1, mean of the defined ones)."""
    f1 = label_rows(e)["F1"].astype(float)
    return int(f1.isna().sum()), f1.mean()


def main(argv=None):
    p = argparse.ArgumentParser(prog="clipmed scoring recount", description=__doc__.split("\n")[0])
    p.add_argument("--predictions", required=True)
    p.add_argument("--etude-tsv", required=True)
    p.add_argument("--max-notes", type=int, default=None)
    a = p.parse_args(argv)

    d = read_predictions(a.predictions, a.max_notes)
    e = read_etude_pivot(a.etude_tsv)
    print("ETUDE attribute rows found:", sorted(e.index))
    ok, lines = compare(d, e)
    for line in lines:
        print(line)
    print("ALL MATCH" if ok else "SOMETHING DIFFERS")
    mp, mr, mf = micro(e)
    print("micro P / R / F1:", mp, mr, mf)
    n_undefined, mean = macro_f1(e)
    print("labels with undefined F1:", n_undefined, "| macro F1 (mean of per-label F1):", mean)
