"""Check the regeneration (regenerate_rows.py). Prints counts only (no note text).

Check 1: align the released sentence_level.csv with the regenerated all_revised.csv WITHIN each note, by
         sentence sequence (not by sent_index); report matched / unmatched rows and label differences.
Check 2 (with --rows-meta): rows_meta.csv, built by our bookkeeping copy of the authors' labelling loop,
         must reproduce all_revised.csv exactly (same rows, same labels, same token counts).
Writes id-only CSVs for local inspection.

Usage:
  python archive/diagnostics/check_regeneration.py --released <...>/sentence_level.csv \
      --regenerated outputs/stage2/all_revised.csv --rows-meta outputs/stage2/rows_meta.csv \
      --out-dir outputs/stage2
"""
import argparse
import ast
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

MED = "I-Medication-related followups"
DIVIDER = re.compile(r"^[-_]{3,}$")


def parse_list(x):
    try:
        v = ast.literal_eval(x)
        return v if isinstance(v, list) else None
    except (ValueError, SyntaxError):
        return None


def sent_text(x):
    if isinstance(x, str) and x.lstrip().startswith("["):
        toks = parse_list(x)
        if toks is not None:
            return " ".join(map(str, toks))
    return "" if pd.isna(x) else str(x)


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def labels(x):
    v = parse_list(x) if isinstance(x, str) else None
    return frozenset(map(str, v)) if v is not None else frozenset()


def category(text, raw):
    t = norm(text)
    if t == "":
        return "empty"
    if DIVIDER.match(t):
        return "divider_only"
    n = len(t.split(" "))
    return "one_token" if n == 1 else "two_or_more_tokens"


def check_instrumented(reg, meta_path):
    meta = pd.read_csv(meta_path)
    m = reg.merge(meta, on=["doc_id", "sent_index"], how="outer", indicator=True, suffixes=("", "_meta"))
    only_reg, only_meta = int((m["_merge"] == "left_only").sum()), int((m["_merge"] == "right_only").sum())
    both = m[m["_merge"] == "both"]
    lab_bad = int((both["labels"] != both["labels_meta"]).sum())
    ntok = both["sentence"].map(lambda x: len(parse_list(x)) if parse_list(x) is not None else -1)
    tok_bad = int((ntok != both["n_tokens"]).sum())
    print("\nINSTRUMENTED PASS vs AUTHORS' all_revised.csv")
    print(f"  rows only in all_revised: {only_reg}, only in rows_meta: {only_meta}, compared: {len(both)}")
    print(f"  label strings differ: {lab_bad}, token counts differ: {tok_bad}")
    print("  reproduces authors' output exactly:", (only_reg + only_meta + lab_bad + tok_bad) == 0)
    print(f"  tokens not found in their row (offset drift): rows affected {int((meta.n_tok_missing > 0).sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--released", required=True)
    ap.add_argument("--regenerated", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rows-meta", default=None, help="rows_meta.csv from regenerate_rows.py (enables check 2)")
    a = ap.parse_args()
    out = Path(a.out_dir)

    rel = pd.read_csv(a.released).sort_values(["doc_id", "sent_index"])
    reg = pd.read_csv(a.regenerated).sort_values(["doc_id", "sent_index"])
    for name, df in (("released", rel), ("regenerated", reg)):
        lit = int(df.sentence.astype(str).str.lstrip().str.startswith("[").sum())
        print(f"{name}: sentence cells that look like token-list literals: {lit} of {len(df)}")

    # is released sent_index contiguous 0..n-1 per note?
    def contiguous(g):
        return list(g.sent_index) == list(range(len(g)))
    for name, df in (("released", rel), ("regenerated", reg)):
        ok = df.groupby("doc_id").apply(contiguous)
        print(f"{name}: notes with sent_index exactly 0..n-1: {int(ok.sum())} of {len(ok)}")

    rel_g = dict(tuple(rel.groupby("doc_id")))
    reg_g = dict(tuple(reg.groupby("doc_id")))
    tot = Counter()
    cats = Counter()
    blocks = Counter()
    per_doc, reg_only_rows, label_diff_rows = [], [], []
    map_rows = []
    for doc in sorted(set(rel_g) | set(reg_g)):
        r = rel_g.get(doc, rel.iloc[0:0])
        g = reg_g.get(doc, reg.iloc[0:0])
        rt = [norm(sent_text(x)) for x in r.sentence]
        gt = [norm(sent_text(x)) for x in g.sentence]
        sm = SequenceMatcher(None, rt, gt, autojunk=False)
        pairs = [(i + k, j + k) for i, j, n in sm.get_matching_blocks() for k in range(n)]
        mr = {i for i, _ in pairs}
        mg = {j for _, j in pairs}
        tot["matched"] += len(pairs)
        tot["released_only"] += len(rt) - len(mr)
        tot["regenerated_only"] += len(gt) - len(mg)
        per_doc.append((doc, len(rt), len(gt), len(pairs)))
        r_idx, g_idx = list(r.sent_index), list(g.sent_index)
        r_lab, g_lab = [labels(x) for x in r.labels], [labels(x) for x in g.labels]
        tot["released_med_rows_total"] += sum(MED in l for l in r_lab)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            rs = "".join(rt[i1:i2]).replace(" ", "")
            gs = "".join(gt[j1:j2]).replace(" ", "")
            kind = "same_chars_resegmented" if rs == gs else "different_chars"
            blocks[(kind, "blocks")] += 1
            blocks[(kind, "released_rows")] += i2 - i1
            blocks[(kind, "regenerated_rows")] += j2 - j1
            ur = set().union(*r_lab[i1:i2]) if i2 > i1 else set()
            ug = set().union(*g_lab[j1:j2]) if j2 > j1 else set()
            if ur == ug:
                blocks[(kind, "blocks_with_same_label_union")] += 1
            if any(MED in l for l in r_lab[i1:i2]):
                blocks[(kind, "blocks_with_released_medication")] += 1
                tot["released_med_rows_unmatched"] += sum(MED in l for l in r_lab[i1:i2])
                if MED not in ug:
                    blocks[(kind, "blocks_where_regenerated_has_no_medication")] += 1
            if any(MED in l for l in g_lab[j1:j2]) and MED not in ur:
                blocks[(kind, "blocks_where_released_has_no_medication")] += 1
        for j in range(len(gt)):
            if j not in mg:
                c = category(gt[j], None)
                cats[c] += 1
                reg_only_rows.append((doc, g_idx[j], c))
        for i, j in pairs:
            map_rows.append((doc, r_idx[i], g_idx[j]))
            if r_lab[i] != g_lab[j]:
                tot["label_differs"] += 1
                if MED in r_lab[i] and MED not in g_lab[j]:
                    tot["med_in_released_only"] += 1
                elif MED in g_lab[j] and MED not in r_lab[i]:
                    tot["med_in_regenerated_only"] += 1
                elif (MED in r_lab[i]) and (MED in g_lab[j]):
                    tot["med_both_other_label_differs"] += 1
                label_diff_rows.append((doc, r_idx[i], g_idx[j]))
            if MED in r_lab[i]:
                tot["released_med_rows_aligned"] += 1

    print("\nALIGNED WITHIN NOTE (sequence match on normalized sentence text)")
    for k in ("matched", "released_only", "regenerated_only", "label_differs",
              "med_in_released_only", "med_in_regenerated_only", "med_both_other_label_differs",
              "released_med_rows_aligned", "released_med_rows_unmatched", "released_med_rows_total"):
        print(f"  {k}: {tot[k]}")
    print("\nUNMATCHED BLOCKS (text-free check: same characters once whitespace is removed?)")
    for kind in ("same_chars_resegmented", "different_chars"):
        print(" ", kind, {k[1]: v for k, v in sorted(blocks.items()) if k[0] == kind})
    print("\nregenerated-only rows by category:", dict(cats))
    nd = sum(1 for _, a_, b_, m in per_doc if a_ != b_)
    print(f"notes whose row counts differ: {nd} of {len(per_doc)}")

    import csv

    def write(path, header, rows):  # plain csv: safe when rows is empty (old pandas is not)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    write(out / "align_per_doc.csv", ["doc_id", "n_released", "n_regenerated", "n_matched"], per_doc)
    write(out / "align_regenerated_only.csv", ["doc_id", "sent_index_regenerated", "category"], reg_only_rows)
    write(out / "align_map.csv", ["doc_id", "sent_index_released", "sent_index_regenerated"], map_rows)
    write(out / "align_label_diffs.csv", ["doc_id", "sent_index_released", "sent_index_regenerated"], label_diff_rows)
    if a.rows_meta:
        check_instrumented(reg, a.rows_meta)
    print("wrote align_per_doc.csv, align_regenerated_only.csv, align_label_diffs.csv, align_map.csv in", out)


if __name__ == "__main__":
    main()
