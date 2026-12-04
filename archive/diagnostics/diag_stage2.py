"""Stage 2 descriptive diagnostics on the regenerated rows (counts only, no note text).

Reads rows_meta.csv and spans_meta.csv from regenerate_rows.py. These describe the AUTHORS' conversion
procedure applied to the JSON notes (107,851 regenerated rows), not the published CSV row by row.

  python archive/diagnostics/diag_stage2.py --rows-meta outputs/stage2/rows_meta.csv --spans-meta outputs/stage2/spans_meta.csv
"""
import argparse

import pandas as pd

MED_TYPE = "Medication-related followups"
MED_LABEL = "I-" + MED_TYPE


def pct(a, b):
    return f"{a} ({100 * a / b:.1f}%)" if b else f"{a} (n/a)"


def bucket(n):
    return "0 rows" if n == 0 else ("1 row" if n == 1 else "2+ rows")


def find_col(cols, prefix):
    hits = [c for c in cols if c.lower().startswith(prefix) and "medication" in c.lower()]
    return hits[0] if len(hits) == 1 else None


def part2(rows, predictions, align_map, seed=1338, n_boot=2000):
    """B: is recall lower on gold-Medication rows that come from a multi-row annotation span?"""
    import numpy as np
    pred = pd.read_csv(predictions)
    gold_c, pred_c = find_col(pred.columns, "gold"), find_col(pred.columns, "pred")
    if gold_c is None or pred_c is None or not {"doc_id", "sent_index"} <= set(pred.columns):
        raise SystemExit(f"could not find doc_id/sent_index/gold/pred Medication columns; columns are: {list(pred.columns)}")
    amap = pd.read_csv(align_map)
    pos = pred[pred[gold_c] == 1][["doc_id", "sent_index", pred_c]]
    m = pos.merge(amap, left_on=["doc_id", "sent_index"], right_on=["doc_id", "sent_index_released"], how="left")
    m = m.merge(rows[["doc_id", "sent_index", "med_span_max_rows", "n_tokens"]].rename(columns={"sent_index": "sent_index_regenerated"}),
                on=["doc_id", "sent_index_regenerated"], how="left")
    print("\nPART 2. B = gold-Medication row comes from a multi-row annotation span (validation predictions)")
    print(f"gold Medication rows: {len(m)}; not aligned to a regenerated row (unmatched blocks): {int(m.med_span_max_rows.isna().sum())}")
    m = m[m.med_span_max_rows.notna()].copy()
    m["inB"] = m.med_span_max_rows >= 2
    m["hit"] = m[pred_c] == 1
    n_in, n_out = int(m.inB.sum()), int((~m.inB).sum())
    rec_in, rec_out = m[m.inB].hit.mean(), m[~m.inB].hit.mean()
    print(f"aligned positives {len(m)}: multi-row {n_in} (coverage {n_in / len(m):.3f}), single-row {n_out}")
    print(f"misses: multi-row {int((~m[m.inB].hit).sum())}, single-row {int((~m[~m.inB].hit).sum())}")
    print(f"recall multi-row {rec_in:.3f}, single-row {rec_out:.3f}; gap (single - multi) {rec_out - rec_in:.3f}; "
          f"recall-deficit count {n_in * (rec_out - rec_in):.1f}")
    g = m.groupby("doc_id").apply(lambda d: pd.Series({
        "in_hit": int((d.inB & d.hit).sum()), "in_n": int(d.inB.sum()),
        "out_hit": int((~d.inB & d.hit).sum()), "out_n": int((~d.inB).sum())}))
    arr = g.values
    rng = np.random.RandomState(seed)
    gaps, defs = [], []
    for _ in range(n_boot):
        t = arr[rng.randint(0, len(arr), len(arr))].sum(axis=0)
        if t[1] > 0 and t[3] > 0:
            gap = t[2] / t[3] - t[0] / t[1]
            gaps.append(gap)
            defs.append(t[1] * gap)
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    dlo, dhi = np.percentile(defs, [2.5, 97.5])
    print(f"note-level bootstrap ({n_boot}, seed {seed}): gap 95% CI [{lo:.3f}, {hi:.3f}]; deficit CI [{dlo:.1f}, {dhi:.1f}]")
    print("exploratory until the freeze; an upper bound on recall to be gained, not an expected gain")

    print("\nOVERLAP with short rows (5 or fewer tokens), aligned gold-Medication rows: n and misses")
    m["short5"] = m.n_tokens <= 5
    for sh in (True, False):
        for b in (True, False):
            sub = m[(m.short5 == sh) & (m.inB == b)]
            print(f"  short5={str(sh):5} multi-row={str(b):5}: n {len(sub):3d}, misses {int((~sub.hit).sum()):3d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-meta", required=True)
    ap.add_argument("--spans-meta", required=True)
    ap.add_argument("--predictions", default=None, help="validation predictions csv (enables part 2)")
    ap.add_argument("--align-map", default=None, help="align_map.csv from check_regeneration.py (needed for part 2)")
    a = ap.parse_args()
    rows = pd.read_csv(a.rows_meta, dtype={"medication_span_idx": str})
    spans = pd.read_csv(a.spans_meta, dtype={"type": str, "rows_hit": str})

    spans["types"] = spans["type"].astype(str).str.split(";")
    spans["is_med"] = spans["types"].map(lambda t: MED_TYPE in t)
    spans["bucket"] = spans["n_rows_hit"].map(bucket)
    print(f"notes {rows.doc_id.nunique()}, rows {len(rows)}, annotation spans {len(spans)}")
    print(f"spans with more than one type: {int(spans['type'].astype(str).str.contains(';').sum())}")

    print("\nA. HOW MANY GENERATED ROWS DOES AN ANNOTATION SPAN TOUCH (authors' procedure)")
    ex = spans.explode("types")
    tab = ex.groupby(["types", "bucket"]).size().unstack(fill_value=0)
    for col in ("0 rows", "1 row", "2+ rows"):
        if col not in tab:
            tab[col] = 0
    tab["total"] = tab[["0 rows", "1 row", "2+ rows"]].sum(axis=1)
    print(tab[["total", "0 rows", "1 row", "2+ rows"]].to_string())

    med_sp = spans[spans.is_med]
    print(f"\nMedication spans: {len(med_sp)}; touching 0 rows: {pct(int((med_sp.n_rows_hit == 0).sum()), len(med_sp))}; "
          f"1 row: {pct(int((med_sp.n_rows_hit == 1).sum()), len(med_sp))}; "
          f"2+ rows: {pct(int((med_sp.n_rows_hit >= 2).sum()), len(med_sp))}; "
          f"max rows touched by one span: {int(med_sp.n_rows_hit.max())}")

    print("\nB. MEDICATION-LABELED ROWS (regenerated)")
    rows["is_med"] = rows["labels"].astype(str).str.contains(MED_LABEL, regex=False)
    lookup = {(d, k): n for d, k, n in zip(spans.doc_id, spans.span_idx, spans.n_rows_hit)}

    def max_rows(r):
        if pd.isna(r.medication_span_idx) or r.medication_span_idx == "":
            return 0
        return max(lookup[(r.doc_id, int(k))] for k in str(r.medication_span_idx).split(";"))

    rows["med_span_max_rows"] = rows.apply(max_rows, axis=1)
    med = rows[rows.is_med].copy()
    n = len(med)
    print(f"Medication rows: {n}")
    print(f"  with no Medication span recorded (should be 0): {int((med.med_span_max_rows == 0).sum())}")
    print(f"  touched only by Medication spans that touch 1 row: {pct(int((med.med_span_max_rows == 1).sum()), n)}")
    print(f"  touched by a Medication span that touches 2+ rows: {pct(int((med.med_span_max_rows >= 2).sum()), n)}")

    print("\nC. REPEATED ROW TEXT WITHIN A NOTE (first-occurrence mapping)")
    print(f"rows whose text appears more than once in their note: {pct(int((rows.n_same_text_in_note > 1).sum()), len(rows))}")
    later = med[med.occurrence > 0]
    print(f"Medication rows that are a later copy (their label comes from the first copy's position): {pct(len(later), n)}")
    print(f"Medication spans touching 0 rows (annotation not reaching any row): {int((med_sp.n_rows_hit == 0).sum())}")

    print("\nD. OFFSET DRIFT (a token not found in its row)")
    print(f"rows with drift: {pct(int((rows.n_tok_missing > 0).sum()), len(rows))}; "
          f"Medication rows with drift: {pct(int((med.n_tok_missing > 0).sum()), n)}")

    if a.predictions:
        if not a.align_map:
            raise SystemExit("--align-map is required with --predictions")
        part2(rows, a.predictions, a.align_map)


if __name__ == "__main__":
    main()
