#!/usr/bin/env python3
"""Text-level overlap check: sampled MIMIC-IV notes against CLIP notes.

MIMIC-III (CLIP) and MIMIC-IV use different identifiers, so ids cannot show overlap. This compares text:
each note is reduced to lowercase alphanumeric tokens, then to word n-gram shingles. For every sampled
MIMIC-IV note, containment = (shingles shared with one CLIP note) / (its usable shingles). Shingles that are
common (template text) are ignored on both sides, so containment reflects note-specific text.

Prints counts and ids only. No note text is printed or written.

  python archive/diagnostics/check_note_overlap.py --rows ~/data/mimic4/rows_sample.csv \
      --clip-dir ~/data/clip/physionet.org/files/mimic-iii-clinical-action/1.0.0 \
      --splits test val train --flag-out ~/data/mimic4/overlap_flags.csv
"""
import argparse
import os
import re
from collections import Counter, defaultdict
from statistics import median

import pandas as pd

TOK = re.compile(r"[a-z0-9]+")


def note_tokens(df, drop=()):
    out = {}
    for doc, g in df.sort_values(["doc_id", "sent_index"]).groupby("doc_id", sort=False):
        toks = []
        for s in g["sentence"].fillna("").astype(str):
            toks.extend(t for t in TOK.findall(s.lower()) if t not in drop)
        out[doc] = toks
    return out


def shingles(toks, n):
    return {hash(tuple(toks[i:i + n])) for i in range(len(toks) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="rows_sample.csv (doc_id, sent_index, sentence, ...)")
    ap.add_argument("--clip-dir", required=True, help="folder with sentence_level.csv and <split>_ids.csv")
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--n", type=int, default=8, help="shingle length in words")
    ap.add_argument("--max-clip-df", type=int, default=2, help="ignore shingles in more CLIP notes than this")
    ap.add_argument("--max-mimic-df", type=int, default=5, help="ignore shingles in more MIMIC-IV notes than this")
    ap.add_argument("--min-shingles", type=int, default=50, help="skip MIMIC-IV notes with fewer usable shingles")
    ap.add_argument("--flag", type=float, default=0.2, help="containment at or above this is written to --flag-out")
    ap.add_argument("--flag-out", default=None)
    a = ap.parse_args()

    rows = pd.read_csv(os.path.expanduser(a.rows), usecols=["doc_id", "sent_index", "sentence"])
    mimic = {d: shingles(t, a.n) for d, t in note_tokens(rows, drop=("redacted",)).items()}
    mdf = Counter(h for s in mimic.values() for h in s)
    usable = {d: {h for h in s if mdf[h] <= a.max_mimic_df} for d, s in mimic.items()}
    print(f"MIMIC-IV notes {len(mimic)} | shingle length {a.n} words")

    clip_dir = os.path.expanduser(a.clip_dir)
    sl = pd.read_csv(os.path.join(clip_dir, "sentence_level.csv"), usecols=["doc_id", "sent_index", "sentence"])
    flags = []
    for split in a.splits:
        ids = set(pd.read_csv(os.path.join(clip_dir, f"{split}_ids.csv"), header=None)[0].astype(int))
        clip = {d: shingles(t, a.n) for d, t in note_tokens(sl[sl.doc_id.isin(ids)]).items()}
        cdf = Counter(h for s in clip.values() for h in s)
        index = defaultdict(list)
        for d, s in clip.items():
            for h in s:
                if cdf[h] <= a.max_clip_df:
                    index[h].append(d)
        scores, skipped = [], 0
        for d, s in usable.items():
            if len(s) < a.min_shingles:
                skipped += 1
                continue
            hits = Counter(c for h in s if h in index for c in index[h])
            best_note, best = (hits.most_common(1)[0] if hits else (None, 0))
            frac = best / len(s)
            scores.append(frac)
            if frac >= a.flag:
                flags.append((split, d, best_note, round(frac, 4), best, len(s)))
        n = len(scores)
        print(f"\n== CLIP {split}: {len(clip)} notes | MIMIC-IV notes compared {n}, skipped (too short) {skipped}")
        for cut in (0.5, 0.2, 0.05):
            print(f"containment >= {cut}: {sum(x >= cut for x in scores)} notes")
        print(f"any shared rare shingle: {sum(x > 0 for x in scores)} notes | median {median(scores):.4f} | max {max(scores):.4f}")
    if a.flag_out:
        out = os.path.expanduser(a.flag_out)
        pd.DataFrame(flags, columns=["split", "mimic4_doc_id", "clip_doc_id", "containment",
                                     "shared", "usable"]).to_csv(out, index=False)
        print(f"\nflagged pairs (containment >= {a.flag}): {len(flags)} -> {out}")


if __name__ == "__main__":
    main()
