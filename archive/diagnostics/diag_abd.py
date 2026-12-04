"""Diagnostics A, row-level B and D on the validation Medication table.
Prints numbers only (never sentence text). Run AFTER the definitions are frozen.
Needs transformers: use .venv-clip. The constants below are the frozen definitions."""
import argparse
import ast
from collections import Counter

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

THRESHOLD = 0.24
NEAR = 0.05
BANDS = [0.0, 0.06, 0.12, 0.18, 0.24]
RARE_MAX = 5          # training count <= 5 is "rare"
RARE_CUT = 0.081      # frozen: all-rows training p75 of the rare-token proportion
FRAG_CUT = 2.0        # frozen: training all-rows p90 of pieces per token
N_BOOT = 2000
SEED = 1338
BINARY = ["short5", "short3", "numeric_only", "punct_only", "first_numeric", "list_marker",
          "consec_pos", "dup_text", "rare_hi", "any_rare", "any_unseen", "frag_hi"]
CONTINUOUS = ["rare_prop", "unseen_prop", "pieces_per_tok"]
OVERLAP = ["short5", "list_marker", "consec_pos", "dup_text", "rare_hi", "frag_hi"]


def train_tokens(cell):
    if cell.startswith("["):
        return [str(t).lower() for t in ast.literal_eval(cell)]
    return cell.lower().split()


def share(words, test):
    return float(np.mean([test(t) for t in words])) if len(words) else np.nan


def ci(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage1", required=True)
    p.add_argument("--sentence-csv", required=True)
    p.add_argument("--train-ids", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out-csv", default=None)
    args = p.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    # training token counts (full training split)
    ids = set(pd.read_csv(args.train_ids, header=None)[0].astype(int))
    tr = pd.read_csv(args.sentence_csv, usecols=["doc_id", "sentence"])
    tr = tr[tr["doc_id"].isin(ids)].dropna(subset=["sentence"])
    counts = Counter()
    for cell in tr["sentence"]:
        counts.update(train_tokens(cell))
    print("training rows:", len(tr), "| distinct token types:", len(counts))

    # validation table
    cols = ["doc_id", "sent_index", "sentence", "gold_medication", "medication_probability",
            "pred_medication", "token_count"]
    df = pd.read_csv(args.stage1, usecols=cols)
    df = df.sort_values(["doc_id", "sent_index"]).reset_index(drop=True)
    df["sentence"] = df["sentence"].fillna("").astype(str)
    low = df["sentence"].str.lower()
    words = low.str.split().map(lambda w: w if isinstance(w, list) else [])

    # row level B flags
    df["short5"] = df["token_count"] <= 5
    df["short3"] = df["token_count"] <= 3
    df["numeric_only"] = words.map(lambda w: len(w) > 0 and all(t.isdigit() for t in w))
    df["punct_only"] = words.map(lambda w: len(w) > 0 and not any(c.isalnum() for t in w for c in t))
    df["first_numeric"] = words.map(lambda w: len(w) > 0 and w[0].isdigit())
#    df["list_marker"] = words.map(
#        lambda w: len(w) > 0 and w[0].isdigit() and (len(w) == 1 or w[1] in (".", ")")))
    df["list_marker"] = words.map(
        lambda w: len(w) > 1 and w[0].isdigit() and w[1] in (".", ")"))
    g = df.groupby("doc_id")["gold_medication"]
    df["consec_pos"] = (g.shift(1) == 1) | (g.shift(-1) == 1)
    df["_t"] = low
    df["dup_text"] = df.groupby(["doc_id", "_t"])["_t"].transform("size") > 1

    # D: rarity and WordPiece fragmentation
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    types = sorted({t for w in words for t in w})
    pieces = {}
    for i in range(0, len(types), 5000):
        chunk = types[i:i + 5000]
        for t, ids_ in zip(chunk, tok(chunk, add_special_tokens=False)["input_ids"]):
            pieces[t] = max(len(ids_), 1)
    df["rare_prop"] = words.map(lambda w: share(w, lambda t: counts.get(t, 0) <= RARE_MAX))
    df["unseen_prop"] = words.map(lambda w: share(w, lambda t: counts.get(t, 0) == 0))
    df["pieces_per_tok"] = words.map(lambda w: share(w, lambda t: pieces[t]))
    df["rare_hi"] = df["rare_prop"] > RARE_CUT
    df["any_rare"] = df["rare_prop"] > 0
    df["any_unseen"] = df["unseen_prop"] > 0
    df["frag_hi"] = df["pieces_per_tok"] > FRAG_CUT

    pos = df[df["gold_medication"] == 1].copy()
    pos["fn"] = pos["pred_medication"] == 0
    pos["margin"] = pos["medication_probability"] - THRESHOLD
    n_pos, n_fn = len(pos), int(pos["fn"].sum())
    print("gold positives:", n_pos, "| FN:", n_fn, "| TP:", n_pos - n_fn,
          "(expected 331 / 103 / 228)")

    # A: score behavior
    print("\n== A: score and threshold behavior ==")
    for name, sub in (("FN", pos[pos["fn"]]), ("TP", pos[~pos["fn"]])):
        q = np.percentile(sub["margin"], [25, 50, 75])
        print("%s margin quartiles: %.3f %.3f %.3f" % ((name,) + tuple(q)))
    fnp = pos[pos["fn"]]
    near = int(((fnp["margin"] >= -NEAR) & (fnp["margin"] < 0)).sum())
    print("FN with -%.2f <= margin < 0: %d of %d" % (NEAR, near, n_fn))
    print("FN counts per probability band", BANDS, ":",
          list(np.histogram(fnp["medication_probability"], bins=BANDS)[0]))

    # bootstrap machinery (note level)
    docs = sorted(df["doc_id"].unique())
    idx = {d: i for i, d in enumerate(docs)}
    doc_i = pos["doc_id"].map(idx).values
    rng = np.random.RandomState(SEED)
    W = rng.multinomial(len(docs), [1.0 / len(docs)] * len(docs), size=N_BOOT).astype(float)
    isfn = pos["fn"].values

    def agg(values):
        out = np.zeros(len(docs))
        np.add.at(out, doc_i, np.asarray(values, dtype=float))
        return out

    npos_doc, nfn_doc = agg(np.ones(len(pos))), agg(isfn)

    def stats(T):
        n_in, fn_in, n_all, fn_all = T[..., 0], T[..., 1], T[..., 2], T[..., 3]
        n_out, fn_out = n_all - n_in, fn_all - fn_in
        with np.errstate(divide="ignore", invalid="ignore"):
            r_in, r_out = 1 - fn_in / n_in, 1 - fn_out / n_out
            gap = r_out - r_in
            return dict(n_in=n_in, fn_in=fn_in, recall_in=r_in, recall_out=r_out,
                        gap=gap, deficit=n_in * gap, coverage=fn_in / fn_all)

    rows = []
    for name in BINARY:
        f = pos[name].values.astype(bool)
        A = np.column_stack([agg(f), agg(f & isfn), npos_doc, nfn_doc])
        pt, bt = stats(A.sum(axis=0)), stats(W @ A)
        g_lo, g_hi = ci(bt["gap"])
        d_lo, d_hi = ci(bt["deficit"])
        rows.append(dict(flag=name, n_in=int(pt["n_in"]), fn_in=int(pt["fn_in"]),
                         coverage=pt["coverage"], recall_in=pt["recall_in"],
                         recall_out=pt["recall_out"], gap=pt["gap"], gap_lo=g_lo, gap_hi=g_hi,
                         deficit=pt["deficit"], def_lo=d_lo, def_hi=d_hi))
    table = pd.DataFrame(rows)
    print("\n== B (row-level) and D (binary flags), among the 331 gold positives ==")
    print(table.round(3).to_string(index=False))

    print("\n== D (continuous), mean among FN vs TP, note-level 95% interval for the difference ==")
    for name in CONTINUOUS:
        v = pos[name].values.astype(float)
        ok = ~np.isnan(v)
        A = np.column_stack([agg(np.where(ok & isfn, v, 0.0)), agg(ok & isfn),
                             agg(np.where(ok & ~isfn, v, 0.0)), agg(ok & ~isfn)])

        def diff(T):
            with np.errstate(divide="ignore", invalid="ignore"):
                return T[..., 0] / T[..., 1] - T[..., 2] / T[..., 3]
        t = A.sum(axis=0)
        lo, hi = ci(diff(W @ A))
        print("%-15s FN %.3f  TP %.3f  diff %.3f  [%.3f, %.3f]"
              % (name, t[0] / t[1], t[2] / t[3], diff(t), lo, hi))

    print("\n== Overlap among the %d FNs (counts of FNs satisfying both flags) ==" % n_fn)
    M = pos.loc[pos["fn"], OVERLAP].astype(int)
    print(pd.DataFrame(M.values.T.dot(M.values), index=OVERLAP, columns=OVERLAP).to_string())

    if args.out_csv:
        table.to_csv(args.out_csv, index=False)
        print("\nwrote", args.out_csv)


if __name__ == "__main__":
    main()
