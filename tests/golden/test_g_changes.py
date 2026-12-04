"""Golden checks against the four numbers/analyze_changes_*.txt files. stdlib only.

The saved cell counts are internally consistent and a table rebuilt from them gives back the first
11 lines. The seed-disagreement lines need the votes, so that check runs only when the vote tables exist."""
import os
import re

import pytest

from paths import NUMBERS, read_text
from clipmed.stats import changes as ch

FILES = {("test", "A"): 54, ("test", "B"): 60, ("val", "A"): 67, ("val", "B"): 60}   # changed rows


def saved(split, name):
    return read_text(NUMBERS, "analyze_changes_%s_%s.txt" % (split, name)).splitlines()


def ints(line):
    return [int(x) for x in re.findall(r"\d+", line)]


@pytest.mark.parametrize("split, name", list(FILES))
def test_saved_counts_are_consistent_and_rebuild(split, name):
    lines = saved(split, name)
    assert len(lines) == 15
    n_rows, n_gold = ints(lines[0])[:2]
    gold, vc, va = [], [], []
    changed = 0
    for g, start in ((1, 2), (0, 7)):
        group = ints(lines[start])[0]
        both_pos, both_neg = ints(lines[start + 1])
        c_only, a_only = ints(lines[start + 2])
        assert both_pos + both_neg + c_only + a_only == group
        assert ints(lines[start + 3]) == ([a_only, c_only] if g == 1 else [c_only, a_only])
        changed += c_only + a_only
        for n, c, a in ((both_pos, 5, 5), (both_neg, 0, 0), (c_only, 5, 0), (a_only, 0, 5)):
            gold += [g] * n
            vc += [c] * n
            va += [a] * n
    assert len(gold) == n_rows and sum(gold) == n_gold
    unstable_changed, total_changed = ints(lines[14])
    assert total_changed == changed == FILES[(split, name)]
    assert unstable_changed <= total_changed
    assert ch.report_lines(name, gold, vc, 5, va, 5)[:12] == lines[:12]


def test_control_side_is_the_same_in_A_and_B():
    for split in ("test", "val"):
        a, b = saved(split, "A"), saved(split, "B")
        assert ints(a[0])[:2] == ints(b[0])[:2]
        assert ints(a[13])[0] == ints(b[13])[0]            # rows unstable in control


@pytest.mark.parametrize("split", ["test", "val"])
def test_full_output_from_vote_table(split):
    path = os.path.join(NUMBERS, "change_votes_%s.csv" % split)
    if not os.path.exists(path):
        pytest.skip("numbers/change_votes_%s.csv not saved yet" % split)
    gold, vc, va, vb = ch.read_vote_table(path)
    assert ch.report_lines("A", gold, vc, 5, va, 5) == saved(split, "A")
    assert ch.report_lines("B", gold, vc, 5, vb, 5) == saved(split, "B")
