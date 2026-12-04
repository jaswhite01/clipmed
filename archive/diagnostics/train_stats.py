"""Training split - descriptive statistics for setting spec cutoffs """
import argparse
import ast
from collections import Counter

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

MEDICATION = "I-Medication-related followups"
PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]
KS = [0, 2, 5, 10]


def tokens_of(cell):
    if cell.startswith("["):
        return [str(t).lower() for t in ast.literal_eval(cell)]
    return cell.lower().split()


def pct(a):
    return " ".join("p%d=%.3g" % (p, v) for p, v in zip(PCTS, np.percentile(a, PCTS)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sentence-csv", required=True)
    p.add_argument("--ids-csv", required=True, help="the TRAIN ids file")
    p.add_argument("--model-dir", required=True, help="for the WordPiece tokenizer")
    args = p.parse_args()

    ids = set(pd.read_csv(args.ids_csv, header=None)[0].astype(int))
    df = pd.read_csv(args.sentence_csv)
    df = df[df["doc_id"].isin(ids)]
    n_all = len(df)
    df = df.dropna(subset=["sentence"]).reset_index(drop=True)
    toks = df["sentence"].map(tokens_of)
    n_tok = toks.map(len).values
    is_med = df["labels"].map(lambda s: MEDICATION in ast.literal_eval(s)).values.astype(bool)
    keep = n_tok > 0
    print("rows: %d | dropped (missing sentence): %d | notes: %d | Medication-positive rows: %d"
          % (len(df), n_all - len(df), df["doc_id"].nunique(), int(is_med.sum())))

    print("\n== sentence length (tokens) ==")
    for name, mask in (("all", keep), ("medication-positive", keep & is_med)):
        a = n_tok[mask]
        print("%s: %s" % (name, pct(a)))
        print("   share <=1: %.3f  <=2: %.3f  <=3: %.3f  <=5: %.3f"
              % tuple((a <= k).mean() for k in (1, 2, 3, 5)))

    note_counts = {d: Counter() for d in df["doc_id"].unique()}
    for d, ts in zip(df["doc_id"], toks):
        note_counts[d].update(ts)
    glob = Counter()
    for nc in note_counts.values():
        glob.update(nc)

    print("\n== token frequency (training split) ==")
    total = sum(glob.values())
    bins = [("1", 1, 1), ("2-5", 2, 5), ("6-10", 6, 10), ("11-50", 11, 50), (">50", 51, 10 ** 12)]
    print("distinct types: %d | token occurrences: %d" % (len(glob), total))
    for label, lo, hi in bins:
        types = [t for t, c in glob.items() if lo <= c <= hi]
        occ = sum(glob[t] for t in types)
        print("count %s: types %.3f of types | occurrences %.3f of tokens"
              % (label, len(types) / len(glob), occ / total))

    print("\n== rarity, leave-one-note-out (mirrors tokens a new note would contain) ==")
    shares = {k: [] for k in KS}
    for d, ts in zip(df["doc_id"], toks):
        if not ts:
            shares_row = None
        c = np.array([glob[t] - note_counts[d][t] for t in ts])
        for k in KS:
            shares[k].append((c <= k).mean() if len(ts) else np.nan)
    for k in KS:
        s = np.array(shares[k])
        for name, mask in (("all", keep), ("medication-positive", keep & is_med)):
            a = s[mask]
            print("train count <= %d | %s: mean=%.3f p50=%.3f p75=%.3f p90=%.3f"
                  % (k, name, a.mean(), *np.percentile(a, [50, 75, 90])))

    print("\n== WordPiece fragmentation ==")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    types = list(glob.keys())
    pieces = {}
    for i in range(0, len(types), 5000):
        chunk = types[i:i + 5000]
        for t, ids_ in zip(chunk, tok(chunk, add_special_tokens=False)["input_ids"]):
            pieces[t] = max(len(ids_), 1)
    for m in (2, 3, 4):
        occ = sum(c for t, c in glob.items() if pieces[t] >= m)
        print("token occurrences split into >=%d pieces: %.3f" % (m, occ / total))
    ratio = np.array([sum(pieces[t] for t in ts) / len(ts) if ts else np.nan for ts in toks])
    for name, mask in (("all", keep), ("medication-positive", keep & is_med)):
        print("pieces per token, %s: %s" % (name, pct(ratio[mask])))


if __name__ == "__main__":
    main()
