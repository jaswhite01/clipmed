"""Regenerate CLIP sentence rows from the character-level JSON notes, using the authors' own code.

Two outputs, both written to --out-dir:
  all_revised.csv   the authors' convert_json_to_csv.py, run UNMODIFIED (the reference).
  rows_meta.csv     one row per generated row: where it was found in the note, how many identical rows
  spans_meta.csv    the note has, and which annotation spans touched it; plus one row per annotation span
                    with the rows it touched. The labels in rows_meta are computed by a copy of the
                    authors' labelling loop that also records this bookkeeping; check_regeneration.py
                    verifies they equal all_revised.csv exactly.
Neither metadata file contains note text.

Run in a venv that has nltk (+punkt), syntok, pandas, tqdm, numpy and NO HuggingFace tokenizers
(the authors' tokenizers.py would clash with it). The authors' heavy imports are stubbed.

  python archive/diagnostics/regenerate_rows.py --authors-code-dir <PhysioNet>/code/data \
      --json-dir <PhysioNet>/character_level --out-dir outputs/stage2
"""
import argparse
import csv
import importlib.util
import json
import os
import runpy
import sys
from collections import Counter
from pathlib import Path
from unittest import mock

MED_TYPE = "Medication-related followups"
PT_LABEL = "Case-specific instructions for patient"
DIVIDERS = ("-----", "_____")
STUBS = ["boto3", "spacy", "stanfordnlp", "pendulum", "sklearn", "sklearn.metrics",
         "sklearn.metrics.pairwise", "scipy"]


# ---- copies of the authors' logic (agreement.py / convert_json_to_csv.py), kept line-for-line in spirit ----
def index_in_span(span, token_start, token_end):
    s, e = int(span["start"]), int(span["end"])
    return (token_start <= s <= token_end or token_start <= e <= token_end
            or s <= token_start <= e or s <= token_end <= e)


def followup_indices(sentences):
    """Rows that convert_json_to_csv.py marks as discharge/follow-up instructions (adds the PT label)."""
    followup, add = [], False
    for ix, sent in enumerate(sentences):
        if add:
            followup.append(ix)
        if sent.endswith(":"):
            if "discharge instructions" in sent.lower() or "followup instructions" in sent.lower():
                if not add:
                    followup.append(ix)
                add = True
            else:
                if not ("date" in sent.lower() or "time" in sent.lower()
                        or "phone" in sent.lower() or "provider" in sent.lower()):
                    add = False
    return followup


def flatten(lol):  # verbatim from authors' agreement.py
    if isinstance(lol[0], list):
        return [l for ll in lol for l in ll]
    else:
        return lol


def types_of(span):
    """A span's type can be one string or a list of strings in the JSON."""
    t = span["type"]
    return list(t) if isinstance(t, list) else [t]


def row_labels(tok_labels):
    """Authors' row-label step (agreement.py) plus the 'NOT' character cleanup from convert_json_to_csv.py."""
    sent_label = set()
    for label in flatten(flatten(tok_labels)):
        if isinstance(label, list):
            sent_label.update(label)
        else:
            sent_label.add(label)
    if "NOT" in sent_label:
        sent_label.remove("NOT")
    for char in "NOT":
        if char in sent_label:
            sent_label.remove(char)
    return sent_label


def label_rows(text, sentences, spans, word_tokenize):
    """Same labelling as authors' get_sentence_level_labels (span-derived labels only), plus bookkeeping.

    Returns (rows, span_rows). rows[r] has first_idx (text.find result), n_tokens, n_tok_missing
    (tokens not found in their row, which shifts later offsets), labels (set of span types) and
    span_hits (indices of spans with a token overlap). span_rows maps span index -> rows it touched.
    """
    rows, span_rows = [], {}
    for r, sentence in enumerate(sentences):
        first_idx = text.find(sentence)
        tokens = word_tokenize(sentence)
        if first_idx == -1:
            if sentence in DIVIDERS:
                rows.append(dict(first_idx=-1, n_tokens=len(tokens), n_tok_missing=0,
                                 labels=row_labels(["NOT"]), span_hits=[]))
                continue
            raise ValueError(f"row {r} not found in note text (the authors' code prints ALERT and exits)")
        if not tokens:
            raise ValueError(f"row {r} has no word tokens (the authors' code would crash)")
        cursor, missing, tok_labels, hits = 0, 0, [], set()
        for token in tokens:
            token_index = sentence[cursor:].find(token)
            if token_index == -1:
                missing += 1
            index = first_idx + token_index + cursor
            cursor += token_index + len(token)
            curr = []
            for k, span in enumerate(spans):
                if span["start"] is None or span["end"] is None:
                    continue
                if index_in_span(span, index, index + len(token)):
                    curr.append(span["type"])
                    hits.add(k)
            tok_labels.append(curr if curr else ["NOT"])
        for k in hits:
            span_rows.setdefault(k, []).append(r)
        rows.append(dict(first_idx=first_idx, n_tokens=len(tokens), n_tok_missing=missing,
                         labels=row_labels(tok_labels), span_hits=sorted(hits)))
    return rows, span_rows


def final_label_string(span_labels, row_index, followup):
    """The exact string convert_json_to_csv.py writes in the labels column."""
    types = set(span_labels)
    if row_index in followup:
        types.add(PT_LABEL)
    return str([f"I-{t}" for t in sorted(types)])


# ---- driver ----
def setup_environment(code_dir):
    for need in ("convert_json_to_csv.py", "agreement.py", "utils.py", "tokenizers.py", "mimic_utils.py", "models.py"):
        if not (code_dir / need).exists():
            sys.exit(f"missing {need} in {code_dir}")
    if importlib.util.find_spec("tokenizers") is not None:
        sys.exit("a package named 'tokenizers' is installed in this env; use a venv without HuggingFace")
    for name in STUBS:
        sys.modules.setdefault(name, mock.MagicMock())
    sys.path.insert(0, str(code_dir))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--authors-code-dir", required=True, type=Path)
    ap.add_argument("--json-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--skip-authors-run", action="store_true", help="reuse an existing all_revised.csv")
    a = ap.parse_args()

    code, json_dir, out = a.authors_code_dir.resolve(), a.json_dir.resolve(), a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in os.listdir(json_dir) if f.endswith(".json"))
    print(f"json files found: {len(files)}")
    setup_environment(code)

    if not a.skip_authors_run:  # step A: the authors' script, unmodified; it reads ./character_level
        link = out / "character_level"
        if not link.exists():
            link.symlink_to(json_dir, target_is_directory=True)
        os.chdir(out)
        runpy.run_path(str(code / "convert_json_to_csv.py"), run_name="__main__")
        print("wrote", out / "all_revised.csv")

    # step B: same segmentation (authors' section_tokenize) + bookkeeping labelling loop
    from nltk import word_tokenize
    from utils import section_tokenize  # authors' module

    rows_out, spans_out = [], []
    for f in files:
        doc = json.load(open(json_dir / f))
        text, spans = doc["text"], doc["spans"]
        sentences, _ = section_tokenize(text, ["wboag"])
        followup = set(followup_indices(sentences))
        rows, span_rows = label_rows(text, sentences, spans, word_tokenize)
        same_text = Counter(sentences)
        seen = Counter()
        for r, (sent, row) in enumerate(zip(sentences, rows)):
            occ = seen[sent]
            seen[sent] += 1
            med = [k for k in row["span_hits"] if MED_TYPE in types_of(spans[k])]
            rows_out.append([doc["id"], r, row["first_idx"], len(sent), occ, same_text[sent], row["n_tokens"],
                             row["n_tok_missing"], len(row["span_hits"]), ";".join(map(str, med)),
                             final_label_string(row["labels"], r, followup)])
        for k, span in enumerate(spans):
            hit = span_rows.get(k, [])
            spans_out.append([doc["id"], k, ";".join(types_of(span)), span["start"], span["end"], len(hit), ";".join(map(str, hit))])

    with open(out / "rows_meta.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "sent_index", "first_idx", "n_chars", "occurrence", "n_same_text_in_note", "n_tokens",
                    "n_tok_missing", "n_span_hits", "medication_span_idx", "labels"])
        w.writerows(rows_out)
    with open(out / "spans_meta.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "span_idx", "type", "start", "end", "n_rows_hit", "rows_hit"])
        w.writerows(spans_out)
    print(f"wrote rows_meta.csv ({len(rows_out)} rows) and spans_meta.csv ({len(spans_out)} spans) in {out}")


if __name__ == "__main__":
    main()
