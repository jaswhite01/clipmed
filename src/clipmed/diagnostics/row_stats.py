"""Per-split row statistics of the CLIP release: notes, rows, rows per note, short and long rows."""
import sys

import pandas as pd

SPLITS = ("train", "val")


def split_line(name, sl, ids):
    """The printed line for one split; sl has doc_id and sentence, ids is the set of note ids."""
    s = sl[sl.doc_id.isin(ids)]
    w = s.sentence.fillna("").str.split().str.len()
    n = s.doc_id.nunique()
    return " ".join(str(x) for x in (
        name, "| notes", n, "| rows", len(s), "| rows/note %.0f" % (len(s) / n),
        "| <=3 words %.1f%%" % (100 * (w <= 3).mean()),
        "| >100 words %.2f%%" % (100 * (w > 100).mean()), "| max words", int(w.max())))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 1:
        print("usage: clipmed diagnostics row-stats <release folder with sentence_level.csv and <split>_ids.csv>", file=sys.stderr)
        return 2
    D = argv[0]
    sl = pd.read_csv(f"{D}/sentence_level.csv", usecols=["doc_id", "sentence"])
    for name in SPLITS:
        ids = set(pd.read_csv(f"{D}/{name}_ids.csv", header=None)[0].astype(int))
        print(split_line(name, sl, ids))
