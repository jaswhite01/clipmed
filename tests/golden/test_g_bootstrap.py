"""Golden checks against numbers/bootstrap_output.txt (needs numpy, pandas for the import).

The saved TP/FP/FN of the 16 models are fed back as one pooled "note"; totals, per-model F1 and the
point values depend on the totals only and must come out as the same strings. The confidence
intervals need the per-note counts, so that check runs only when the count table exists."""
import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")

from paths import NUMBERS, read_text
from clipmed.stats import bootstrap as bs

SAVED = read_text(NUMBERS, "bootstrap_output.txt").splitlines()
COUNT_TABLE = os.path.join(NUMBERS, "per_note_counts_test.csv")


def before_interval(line):
    return line.split("  [")[0]


def test_saved_file_shape():
    assert len(SAVED) == 53
    assert SAVED[0] == "notes 100 | models 16 | gold positives 239"
    assert [l.split()[0] for l in SAVED[2:18]] == bs.model_names()


def test_point_values_from_saved_counts():
    names = bs.model_names()
    arr = np.array([[[int(v) for v in l.split()[1:4]]] for l in SAVED[2:18]], dtype=np.int64)
    assert arr.shape == (16, 1, 3)
    assert set((arr[:, 0, 0] + arr[:, 0, 2]).tolist()) == {239}
    got = bs.report_lines(names, arr, np.ones((1, 1), dtype=np.int64))
    assert len(got) == 53
    assert got[0] == "notes 1 | models 16 | gold positives 239"
    assert got[1:18] == SAVED[1:18]                       # header and the 16 model lines with F1
    n_interval = 0
    for g, s in zip(got[18:], SAVED[18:]):
        if "  [" in s:
            n_interval += 1
            assert before_interval(g) == before_interval(s)   # arm point value or point difference
        else:
            assert g == s
    assert n_interval == 24                               # 12 arm/released lines + 12 differences


@pytest.mark.skipif(not os.path.exists(COUNT_TABLE), reason="numbers/per_note_counts_test.csv not saved yet")
def test_full_output_from_count_table():
    names, arr = bs.read_count_table(COUNT_TABLE)
    assert names == bs.model_names() and arr.shape == (16, 100, 3)
    assert bs.run(arr, names) == SAVED
