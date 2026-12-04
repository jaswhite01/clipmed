"""Builds medication table from a predictions file and the CLIP sentence.csv."""
import argparse
import ast
import os
import sys

import numpy as np
import pandas as pd

MEDICATION = "I-Medication-related followups"


def to_tokens(cell):
    if isinstance(cell, str) and cell.startswith("["):
        return [str(t) for t in ast.literal_eval(cell)]
    return str(cell).split()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--sentence-csv", required=True)
    p.add_argument("--ids-csv", required=True)
    p.add_argument("--thresholds", required=True)
    p.add_argument("--clip-dir", required=True)
    p.add_argument("--split-name", default="val")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    sys.path.append(os.path.join(args.clip_dir, "sentclf"))
    from constants import LABEL_TYPES
    threshold = float(np.load(args.thresholds)[LABEL_TYPES.index(MEDICATION)])

    ids = set(pd.read_csv(args.ids_csv, header=None)[0].astype(int))
    raw = pd.read_csv(args.sentence_csv)
    raw = raw[raw["doc_id"].isin(ids)].sort_values(["doc_id", "sent_index"], kind="mergesort").reset_index(drop=True)

    steps = raw.groupby("doc_id")["sent_index"].diff().dropna()
    assert (steps == 1).all(), "index gaps: neighbor sentences would be wrong"

    tokens = raw["sentence"].map(to_tokens)
    raw["sentence"] = tokens.map(" ".join)
    raw["token_count"] = tokens.map(len)
    raw["character_count"] = raw["sentence"].map(len)
    raw["gold_from_raw"] = raw["labels"].map(lambda s: int(MEDICATION in ast.literal_eval(s)))

    by_doc = raw.groupby("doc_id")["sentence"]
    for k in (2, 1):
        raw["sent_minus_%d" % k] = by_doc.shift(k).fillna("<doc_start>")
        raw["sent_plus_%d" % k] = by_doc.shift(-k).fillna("<doc_end>")

    pred = pd.read_csv(args.predictions, usecols=["doc_id", "sent_index", "gold_medication",
                                                   "prob_medication", "pred_medication"])
    df = raw.merge(pred, on=["doc_id", "sent_index"], how="left", validate="one_to_one")
    df = df.rename(columns={"prob_medication": "medication_probability"})
    df["medication_threshold"] = threshold
    df["distance_from_threshold"] = df["medication_probability"] - threshold
    code = df["gold_medication"].astype(int).astype(str) + df["pred_medication"].astype(int).astype(str)
    df["error_type"] = code.map({"11": "TP", "10": "FN", "01": "FP", "00": "TN"})
    df["split"] = args.split_name

    counts = df["error_type"].value_counts()
    n_pos = int(df["gold_medication"].sum())
    checks = {
        "one row per (doc_id, sent_index)": not df.duplicated(["doc_id", "sent_index"]).any(),
        "rows match source file": len(df) == len(raw) == len(pred),
        "every row has a prediction": bool(df["medication_probability"].notna().all()),
        "gold matches raw labels": bool((df["gold_medication"] == df["gold_from_raw"]).all()),
        "TP+FN == gold positives": counts.get("TP", 0) + counts.get("FN", 0) == n_pos,
        "FP+TN == gold negatives": counts.get("FP", 0) + counts.get("TN", 0) == len(df) - n_pos,
        "pred == (prob > threshold)": bool(((df["medication_probability"] > threshold).astype(int) == df["pred_medication"]).all()),
    }
    for name, ok in checks.items():
        print(("PASS  " if ok else "FAIL  ") + name)
    print("threshold:", threshold, "| counts:", counts.to_dict())
    assert all(checks.values()), "integrity check failed; table not written"

    cols = ["doc_id", "sent_index", "sentence", "gold_medication", "medication_probability",
            "medication_threshold", "pred_medication", "error_type", "distance_from_threshold",
            "token_count", "character_count", "sent_minus_2", "sent_minus_1",
            "sent_plus_1", "sent_plus_2", "split"]
    df[cols].to_csv(args.out, index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
