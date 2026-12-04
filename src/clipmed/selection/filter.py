"""Select candidate rows by matching the nine patterns against the focus sentence. stdlib only."""
import csv
import sys
from pathlib import Path

from clipmed.common.io import raise_csv_field_limit
from clipmed.common.patterns import NINE_PATTERNS, match_groups

OUT_HEADER = ["doc_id", "sent_index", "sentence", "flags"]
SHORT_WORDS = 3                      # a hit with at most this many words counts as short


def new_tally():
    """(per-pattern counts in dictionary order, totals)."""
    return {k: 0 for k in NINE_PATTERNS}, {"rows": 0, "any": 0, "multi": 0, "short_hit": 0}


def iter_hits(rows, counts, totals):
    """Yield an output row for each input row with a hit, updating counts and totals as it goes."""
    for r in rows:
        totals["rows"] += 1
        hits = match_groups(r["sentence"])
        for k in hits:
            counts[k] += 1
        if hits:
            totals["any"] += 1
            totals["multi"] += len(hits) > 1
            totals["short_hit"] += len(r["sentence"].split()) <= SHORT_WORDS
            yield [r["doc_id"], r["sent_index"], r["sentence"], ",".join(hits)]


def filter_rows(rows):
    """(output rows, per-pattern counts, totals) for an iterable of dicts with doc_id,
    sent_index, sentence."""
    counts, totals = new_tally()
    return list(iter_hits(rows, counts, totals)), counts, totals


def report_lines(counts, totals):
    """The printed summary, line by line; raises ZeroDivisionError after the first line when there are no rows."""
    total = totals["rows"]
    yield "rows %s" % total
    for k, v in counts.items():
        yield "%-12s %7d  (%.2f%%)" % (k, v, 100.0 * v / total)
    yield "ANY          %7d  (%.2f%%) | with 2+ patterns %d | hits with <=3 words %d" % (
        totals["any"], 100.0 * totals["any"] / total, totals["multi"], totals["short_hit"])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 2:
        print("usage: clipmed selection filter <rows> <out>", file=sys.stderr)
        return 2
    rows_path, out_path = Path(argv[0]).expanduser(), Path(argv[1]).expanduser()
    raise_csv_field_limit()
    counts, totals = new_tally()
    with open(rows_path, newline="", encoding="utf-8") as f, open(out_path, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(OUT_HEADER)
        for row in iter_hits(csv.DictReader(f), counts, totals):
            w.writerow(row)
    for line in report_lines(counts, totals):
        print(line)
