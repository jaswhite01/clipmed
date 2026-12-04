"""data/rows.py with a stand-in splitter and tokenizer (invented words only). stdlib only."""
import csv
import gzip
import random

import pytest

from clipmed.data import rows as dr


def fake_split(text, tokenizers):
    """Stand-in for the authors' section_tokenize: one row per non-empty line."""
    assert tokenizers == ["wboag"]
    return [s for s in text.split("\n") if s != ""], None


def write_gz(path, n):
    with gzip.open(str(path), "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["note_id", "subject", "text"])
        w.writerows(["N%03d" % i, i, "zorb %d\nflim" % i] for i in range(n))


@pytest.mark.parametrize("n_stream,n", [(7, 10), (10, 10), (40, 10), (40, 1), (0, 5)])
def test_sample_equals_a_reference_reservoir_loop(tmp_path, n_stream, n):
    gz = tmp_path / "notes.csv.gz"
    write_gz(gz, n_stream)
    got = [r["note_id"] for r in dr.sample_notes(str(gz), n, 1337)]
    rng, ref = random.Random(1337), []
    for i in range(n_stream):
        if i < n:
            ref.append("N%03d" % i)
        else:
            j = rng.randint(0, i)
            if j < n:
                ref[j] = "N%03d" % i
    assert got == ref and len(got) == min(n, n_stream)
    if n_stream <= n:
        assert got == ["N%03d" % i for i in range(n_stream)]              # a short stream is kept whole, in order


def test_sample_depends_on_the_seed_only(tmp_path):
    gz = tmp_path / "notes.csv.gz"
    write_gz(gz, 60)
    a, b, c = (dr.sample_notes(str(gz), 8, s) for s in (1337, 1337, 1338))
    assert a == b and a != c
    assert set(a[0]) == {"note_id", "subject", "text"}                    # whole rows, all columns


def test_two_underscores_stay_three_or_more_are_replaced():
    assert dr.replace_blanks("zorb __ flim ___ quax _____ _", "redacted") == "zorb __ flim redacted quax redacted _"
    assert dr.replace_blanks("a___b", "X") == "aXb" and dr.replace_blanks("zorb", "X") == "zorb"


def test_build_rows_ids_labels_and_note_map():
    sample = [{"note_id": "N9", "text": "zorb ___\n\nflim:"}, {"note_id": "N2", "text": "quax"}, {"note_id": "N5", "text": ""}]
    rows, note_map = dr.build_rows(sample, "redacted", fake_split)
    assert rows == [[0, 0, "zorb redacted", "[]"], [0, 1, "flim:", "[]"], [1, 0, "quax", "[]"]]
    assert note_map == [[0, "N9"], [1, "N2"], [2, "N5"]]                  # doc_id = position in the sample; a note without rows keeps its id


def test_a_splitter_that_returns_a_non_string_is_refused():
    bad = lambda text, toks: ([text, object()], None)                    # what a mocked dependency would hand back
    with pytest.raises(AssertionError):
        dr.build_rows([{"note_id": "N1", "text": "zorb"}], "X", bad)
    with pytest.raises(AssertionError):
        dr.split_stats([{"note_id": "N1", "text": "zorb"}], None, bad)


def test_tokenize_cell_is_a_list_literal_of_strings():
    assert dr.tokenize_cell("zorb flim's \"quax\"", str.split) == "['zorb', \"flim's\", '\"quax\"']"
    assert dr.tokenize_cell("zorb", lambda s: [s, 5]) == "['zorb', '5']"  # tokens are made str
    assert dr.tokenize_cell("", str.split) == "[]"


def test_tokenize_rows_counts_zero_token_rows(tmp_path):
    src, dst = str(tmp_path / "rows.csv"), str(tmp_path / "tok.csv")
    with open(src, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "sent_index", "sentence", "labels"])
        w.writerows([[0, 0, "zorb flim", "[]"], [0, 1, "   ", "[]"], [1, 0, "", "[]"], [1, 1, "quax, yim", "['x']"]])
    assert dr.tokenize_rows(src, dst, str.split) == (4, 2)
    out = list(csv.reader(open(dst, newline="", encoding="utf-8")))
    assert out[0] == ["doc_id", "sent_index", "sentence", "labels"]
    assert out[1:] == [["0", "0", "['zorb', 'flim']", "[]"], ["0", "1", "[]", "[]"], ["1", "0", "[]", "[]"], ["1", "1", "['quax,', 'yim']", "['x']"]]


@pytest.mark.parametrize("s,token,cat", [
    ("___", None, 0), (" __ : ", None, 0), ("-- :", None, 0),            # no letter or digit wins over the colon
    ("redacted", "redacted", 0), (" redacted ", "redacted", 0),          # the row is exactly the token
    ("redacted", None, 3),                                               # without a token it is a plain word
    ("redacted:", "redacted", 1), ("zorb:", None, 1), ("5:", None, 1),   # colon wins over digit
    ("zorb 5", None, 2), ("___ 5", None, 2),
    ("zorb", None, 3), ("zorb_flim", None, 3),
])
def test_short_category_precedence(s, token, cat):
    assert dr.short_category(s, token) == dr.SHORT_KEYS[cat]


def test_split_stats_without_and_with_a_token():
    sample = [{"note_id": "N1", "text": "zorb ___ flim quax yim\n__\nmepo:\n5 drun"}, {"note_id": "N2", "text": "silk"}]
    st = dr.split_stats(sample, None, fake_split)
    assert st["rows_per_note"] == [4, 1] and st["lens"] == [5, 1, 1, 2, 1]
    assert st["chars"] == [len(sample[0]["text"]), 4] and st["blanks"] == [2, 0]       # runs of two or more, raw text
    assert st["rows_with_blank"] == 2
    assert st["short"] == {dr.SHORT_KEYS[0]: 1, dr.SHORT_KEYS[1]: 1, dr.SHORT_KEYS[2]: 1, dr.SHORT_KEYS[3]: 1}
    st = dr.split_stats(sample, "redacted", fake_split)
    assert st["blanks"] == [2, 0]                                                    # still counted on the raw text
    assert st["rows_with_blank"] == 1                                                # rows holding the token; "__" is left in place
    assert st["short"][dr.SHORT_KEYS[0]] == 1


def test_stats_lines_format_and_empty_cases():
    sample = [{"note_id": "N1", "text": "zorb ___ flim quax yim\n__\nmepo:\n5 drun"}, {"note_id": "N2", "text": "silk"}]
    lines = list(dr.stats_lines(dr.split_stats(sample, None, fake_split)))
    assert lines == [
        "rows/note  min 1  median 2  mean 2  max 4  (CLIP ~150)",
        "chars/note mean %.0f | raw blank runs/note mean 1.0" % ((len(sample[0]["text"]) + 4) / 2),
        "rows total 5 | with blank/token 40.0% | <=3 words 80.0% | >100 words 0.00% | max words 5",
        "short rows | bare blank / no letters-digits       1  (25.0%)",
        "short rows | ends with colon                      1  (25.0%)",
        "short rows | has a digit                          1  (25.0%)",
        "short rows | other                                1  (25.0%)",
    ]
    with pytest.raises(ValueError):
        next(dr.stats_lines(dr.split_stats([], None, fake_split)))                    # no note: min() of nothing
    gen = dr.stats_lines(dr.split_stats([{"note_id": "N1", "text": "zorb flim quax yim"}], None, fake_split))
    assert [next(gen) for _ in range(3)][2].startswith("rows total 1 ")
    with pytest.raises(ZeroDivisionError):
        next(gen)                                                                    # no short row: 0 / 0 after three lines
