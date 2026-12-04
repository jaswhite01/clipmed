"""Unit tests of clipmed.stats.changes. stdlib only."""
import csv

import pytest

from clipmed.stats import changes as ch


def write(path, rows, extra_col=True):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "sent_index", "gold_medication", "pred_medication"] + (["model_input"] if extra_col else []))
        for r in rows:
            w.writerow(list(r) + (["zorb flim"] if extra_col else []))
    return str(path)


def test_majority_and_tie():
    assert ch.majority([0, 2, 3, 5], 5) == [False, False, True, True]
    assert ch.majority([1, 2, 3], 4) == [False, False, True]          # 2 of 4 is a tie: not predicted


def test_unstable():
    assert ch.unstable([0, 1, 4, 5], 5) == [False, True, True, False]


def test_votes():
    assert ch.votes([[1, 0, 1], [1, 0, 0], [1, 1, 0]]) == [3, 1, 1]


def test_load_reads_floats_and_overwrites_duplicates(tmp_path):
    p = write(tmp_path / "a.csv", [(1, 0, "1.0", "0.0"), (1, 1, 0, 1), (1, 0, 1, 1)])
    assert ch.load_predictions(p) == {("1", "0"): (1, 1), ("1", "1"): (0, 1)}   # last duplicate wins


def test_stack_sorts_keys_as_strings_and_checks(tmp_path):
    a = write(tmp_path / "a.csv", [(10, 0, 1, 1), (9, 0, 0, 0)])
    b = write(tmp_path / "b.csv", [(9, 0, 0, 1), (10, 0, 1, 0)])
    keys, gold, preds = ch.stack([a, b])
    assert keys == [("10", "0"), ("9", "0")] and gold == [1, 0] and preds == [[1, 0], [0, 1]]
    c = write(tmp_path / "c.csv", [(9, 0, 0, 1)])
    with pytest.raises(SystemExit, match="row set differs in .*c.csv"):
        ch.stack([a, c])
    d = write(tmp_path / "d.csv", [(9, 0, 1, 1), (10, 0, 1, 0)])
    with pytest.raises(SystemExit, match="gold labels differ in .*d.csv"):
        ch.stack([a, d])


def test_compare_files_rejects_different_rows(tmp_path):
    a = write(tmp_path / "a.csv", [(1, 0, 1, 1)])
    b = write(tmp_path / "b.csv", [(2, 0, 1, 1)])
    with pytest.raises(SystemExit, match="control and arm cover different rows or gold labels"):
        ch.compare_files([a], [b])


def test_report_on_a_hand_table():
    #        gold  control votes  arm votes
    rows = [(1, 5, 5),     # both predict
            (1, 3, 2),     # control only (true positive lost), unstable in both
            (1, 0, 4),     # arm only (false negative fixed), unstable in arm
            (1, 0, 0),     # both not
            (0, 5, 0),     # false positive removed, stable in both
            (0, 2, 3),     # false positive added, unstable
            (0, 1, 0)]     # both not, unstable in control
    gold, vc, va = zip(*rows)
    assert ch.report_lines("A", list(gold), list(vc), 5, list(va), 5) == [
        "rows 7 | gold Medication 4 | seeds control 5, A 5",
        "",
        "gold positive (4 rows), majority vote",
        "  both predict Medication 1 | both predict not 1",
        "  control only predicts Medication 1 | A only predicts Medication 1",
        "  -> false negatives fixed by A: 1; true positives lost: 1",
        "",
        "gold negative (3 rows), majority vote",
        "  both predict Medication 0 | both predict not 1",
        "  control only predicts Medication 1 | A only predicts Medication 1",
        "  -> false positives removed by A: 1; false positives added: 1",
        "",
        "seed disagreement (rows where seeds within a condition disagree)",
        "  control 3 | A 3",
        "  of the majority-vote changes above, rows unstable in control or A: 3 of 4",
    ]


def test_vote_table_round_trip(tmp_path):
    gold = [1, 1, 0, 0, 0, 1]
    vc, va, vb = [5, 5, 0, 0, 2, 3], [4, 4, 0, 0, 3, 3], [5, 5, 1, 1, 0, 0]
    table = ch.vote_table(gold, vc, va, vb)
    assert table == [(0, 0, 0, 1, 2), (0, 2, 3, 0, 1), (1, 3, 3, 0, 1), (1, 5, 4, 5, 2)]
    path = str(tmp_path / "v.csv")
    ch.write_vote_table(path, table)
    g2, c2, a2, b2 = ch.read_vote_table(path)
    assert open(path).readline().strip() == "gold,votes_control,votes_A,votes_B,n_rows"
    for name, arm, arm2 in (("A", va, a2), ("B", vb, b2)):
        assert ch.report_lines(name, gold, vc, 5, arm, 5) == ch.report_lines(name, g2, c2, 5, arm2, 5)
