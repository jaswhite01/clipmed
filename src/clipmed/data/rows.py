"""Sample MIMIC-IV notes, split them, tokenize them and report row statistics."""
import ast
import csv
import gzip
import re
import statistics
import sys
import time
from pathlib import Path

from clipmed.common.io import raise_csv_field_limit
from clipmed.common.sampling import reservoir_sample

SPLIT_ARG = ["wboag"]                    # tokenizer list passed to the authors' section_tokenize
ROWS_HEADER = ["doc_id", "sent_index", "sentence", "labels"]
MAP_HEADER = ["doc_id", "note_id"]
SHORT_KEYS = ["bare blank / no letters-digits", "ends with colon", "has a digit", "other"]
BLANK_RUN = re.compile(r"_{2,}")
SHORT_WORDS = 3


def replace_blanks(text, token):
    """Runs of three or more underscores become the token (two underscores stay)."""
    return re.sub(r"_{3,}", token, text)


def sample_notes(gz_path, n, seed):
    """Reservoir sample of n rows (dicts) from a gzipped csv, in reservoir order."""
    with gzip.open(gz_path, "rt", encoding="utf-8", newline="") as f:
        return reservoir_sample(csv.DictReader(f), n, seed)


def iter_note_rows(sample, token, section_tokenize):
    """Per sampled note: ([doc_id, note_id], [[doc_id, k, sentence, "[]"], ...]). The labels
    cell is "[]": MIMIC-IV has no gold labels. AssertionError if the splitter returns a non-str."""
    for doc_id, row in enumerate(sample):
        text = replace_blanks(row["text"], token)
        sents, _ = section_tokenize(text, SPLIT_ARG)
        assert all(isinstance(s, str) for s in sents)
        yield [doc_id, row["note_id"]], [[doc_id, k, s, "[]"] for k, s in enumerate(sents)]


def build_rows(sample, token, section_tokenize):
    """(rows, note map) for the whole sample."""
    rows, note_map = [], []
    for map_row, note_rows in iter_note_rows(sample, token, section_tokenize):
        note_map.append(map_row)
        rows.extend(note_rows)
    return rows, note_map


def tokenize_cell(sentence, word_tokenize):
    """repr of the token list (each token a str); asserts that it reads back as that list."""
    toks = [str(t) for t in word_tokenize(sentence)]
    cell = repr(toks)
    assert ast.literal_eval(cell) == toks
    return cell


def tokenize_rows(src, dst, word_tokenize):
    """Copy src to dst with the sentence replaced by its token-list cell.
    Returns (rows, rows with zero tokens)."""
    n = empty = 0
    with open(src, newline="", encoding="utf-8") as f, open(dst, "w", newline="", encoding="utf-8") as g:
        r, w = csv.DictReader(f), csv.writer(g)
        w.writerow(ROWS_HEADER)
        for row in r:
            cell = tokenize_cell(row["sentence"], word_tokenize)
            n += 1
            empty += cell == "[]"
            w.writerow([row["doc_id"], row["sent_index"], cell, row["labels"]])
    return n, empty


def short_category(s, token):
    """Category of a row with at most three words, first rule that holds: no letter or digit
    once underscores are removed, or the row is exactly the token; ends with a colon; has a
    digit; other."""
    t = s.strip()
    if (not re.search(r"[A-Za-z0-9]", t.replace("_", ""))) or (token and t == token):
        return SHORT_KEYS[0]
    elif t.endswith(":"):
        return SHORT_KEYS[1]
    elif re.search(r"\d", t):
        return SHORT_KEYS[2]
    return SHORT_KEYS[3]


def split_stats(sample, token, section_tokenize):
    """Per-note rows, characters and blank runs (raw text); token None counts rows with a blank run, otherwise rows holding the token."""
    mark = re.compile(re.escape(token)) if token else BLANK_RUN
    prep = (lambda t: replace_blanks(t, token)) if token else (lambda t: t)
    st = {"rows_per_note": [], "chars": [], "blanks": [], "lens": [], "rows_with_blank": 0,
          "short": {k: 0 for k in SHORT_KEYS}}
    for row in sample:
        raw = row["text"]
        sents, _ = section_tokenize(prep(raw), SPLIT_ARG)
        assert all(isinstance(s, str) for s in sents)
        st["rows_per_note"].append(len(sents))
        st["chars"].append(len(raw))
        st["blanks"].append(len(BLANK_RUN.findall(raw)))
        for s in sents:
            st["lens"].append(len(s.split()))
            st["rows_with_blank"] += bool(mark.search(s))
            if len(s.split()) <= SHORT_WORDS:
                st["short"][short_category(s, token)] += 1
    return st


def stats_lines(st):
    """The printed statistics, line by line; an empty sample or no short row raises after the lines before it."""
    rows_per_note, chars, blanks, lens, short = st["rows_per_note"], st["chars"], st["blanks"], st["lens"], st["short"]
    yield "rows/note  min %d  median %d  mean %.0f  max %d  (CLIP ~150)" % (
        min(rows_per_note), statistics.median(rows_per_note), statistics.mean(rows_per_note), max(rows_per_note))
    yield "chars/note mean %.0f | raw blank runs/note mean %.1f" % (statistics.mean(chars), statistics.mean(blanks))
    tot = len(lens)
    yield "rows total %d | with blank/token %.1f%% | <=3 words %.1f%% | >100 words %.2f%% | max words %d" % (
        tot, 100.0 * st["rows_with_blank"] / tot, 100.0 * sum(l <= 3 for l in lens) / tot,
        100.0 * sum(l > 100 for l in lens) / tot, max(lens))
    ns = sum(short.values())
    for k, v in short.items():
        yield "short rows | %-32s %5d  (%.1f%%)" % (k, v, 100.0 * v / ns)


def _authors_splitter(code_dir):
    from clipmed.data.authors_env import setup_environment
    setup_environment(code_dir)
    from utils import section_tokenize          # the authors' utils.py, now first on sys.path
    return section_tokenize


def main_build(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 6:
        print("usage: clipmed data build-rows <discharge.csv.gz> <the authors' data/ directory> <out_dir> <n> <seed> <blank token>", file=sys.stderr)
        return 2
    path, code_dir, out_dir = argv[0], Path(argv[1]).expanduser(), Path(argv[2]).expanduser()
    n, seed, token = int(argv[3]), int(argv[4]), argv[5]
    section_tokenize = _authors_splitter(code_dir)
    raise_csv_field_limit()
    sample = sample_notes(path, n, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    nrows = 0
    with open(out_dir / "rows_sample.csv", "w", newline="", encoding="utf-8") as fr, \
         open(out_dir / "note_map.csv", "w", newline="", encoding="utf-8") as fm:
        wr, wm = csv.writer(fr), csv.writer(fm)
        wr.writerow(ROWS_HEADER)
        wm.writerow(MAP_HEADER)
        for map_row, note_rows in iter_note_rows(sample, token, section_tokenize):
            wm.writerow(map_row)
            for r in note_rows:
                wr.writerow(r)
                nrows += 1
    print("notes", len(sample), "| rows", nrows, "| wrote", out_dir)


def main_tokenize(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 2:
        print("usage: clipmed data tokenize-rows <rows_sample.csv> <rows_tok.csv>", file=sys.stderr)
        return 2
    from nltk.tokenize import word_tokenize
    src, dst = argv[0], argv[1]
    raise_csv_field_limit()
    n, empty = tokenize_rows(src, dst, word_tokenize)
    print("rows", n, "| rows with zero tokens", empty)


def main_check_split(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 4:
        print("usage: clipmed data check-split <discharge.csv.gz> <the authors' data/ directory> <n> <seed> [blank token]", file=sys.stderr)
        return 2
    path, code_dir, n, seed = argv[0], Path(argv[1]).expanduser(), int(argv[2]), int(argv[3])
    token = argv[4] if len(argv) > 4 else None
    section_tokenize = _authors_splitter(code_dir)
    raise_csv_field_limit()
    sample = sample_notes(path, n, seed)
    print("notes sampled:", len(sample), "| blank token:", token)
    t0 = time.time()
    st = split_stats(sample, token, section_tokenize)
    print("split time (s): %.1f" % (time.time() - t0))
    for line in stats_lines(st):
        print(line)
