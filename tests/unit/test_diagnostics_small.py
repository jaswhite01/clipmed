"""diagnostics/rules.py, threshold_cost.py, row_stats.py on invented data."""
import pytest

from clipmed.diagnostics import rules


def mi(focus, n_parts=5):
    parts = ["zorb", "flim", focus, "quax", "yim"][:n_parts] if n_parts <= 5 else ["zorb", "flim", focus, "quax", "yim", "mepo"]
    return " [SEP] ".join(parts)


def row(focus, gold, pred, n_parts=5):
    return {"model_input": mi(focus, n_parts), "gold_medication": gold, "pred_medication": pred}


def test_focus_is_the_third_of_exactly_five_parts():
    assert rules.focus_sentence(mi("tavi until")) == "tavi until"
    assert rules.focus_sentence(mi("tavi", 4)) is None and rules.focus_sentence(mi("tavi", 6)) is None
    assert rules.focus_sentence("a [SEP] b [SEP]  [SEP] d [SEP] e") == ""       # an empty focus is still a focus
    assert rules.focus_sentence("a [SEP]b [SEP] c [SEP] d [SEP] e") is None      # the separator needs both spaces


@pytest.mark.parametrize("sentence,sets", [
    ("zorb until flim", {"old_any"}),
    ("started zorb", {"old_any", "verb_only"}),
    ("zorb 5 mg", {"evidence_only"}),
    ("take zorb daily", {"old_any", "verb_only", "evidence_only", "verb+evidence", "new_any"}),
    ("zorb for 3 days po", {"old_any", "evidence_only", "duration+evid", "new_any"}),
    ("zorb flim", set()),
])
def test_rule_sets_on_invented_sentences(sentence, sets):
    stat, total, gold_total, skipped = rules.rule_stats([row(sentence, "1", "0")])
    assert {k for k, st in stat.items() if st["hits"]} == sets
    assert (total, gold_total, skipped) == (1, 1, 0)


def test_rule_stats_counts_and_the_unpredicted_subset():
    rows = [row("started zorb", "1", "1"), row("started flim", "1.0", "0.0"), row("started quax", "0", "0"),
            row("zorb", "1", "0"), row("started yim", "1", "0", n_parts=4), row("only one part", "1", "0", n_parts=1)]
    stat, total, gold_total, skipped = rules.rule_stats(rows)
    assert (total, gold_total, skipped) == (4, 3, 2)                             # skipped rows count nowhere else
    assert stat["verb_only"] == {"hits": 3, "tp": 2, "neg_hits": 2, "neg_tp": 1}
    assert list(stat) == ["old_any", "verb_only", "evidence_only", "verb+evidence", "duration+evid", "new_any"]
    lines = rules.report_lines(stat, total, gold_total, skipped)
    assert lines[0] == "rows 4 | skipped 2 | gold Medication 3" and len(lines) == 8
    assert lines[3] == "verb_only            3    0.667    0.667 |         2         1      0.500          250"
    assert lines[4] == "evidence_only        0    0.000    0.000 |         0         0      0.000            0"   # no hit: 0, not an error


def test_rule_report_without_rows():
    stat, total, gold_total, skipped = rules.rule_stats([])
    assert rules.report_lines(stat, total, gold_total, skipped)[0] == "rows 0 | skipped 0 | gold Medication 0"


# threshold_cost, row_stats (pandas)

pd = pytest.importorskip("pandas")
from clipmed.diagnostics import row_stats, threshold_cost as tc      # noqa: E402


def test_find_col():
    cols = ["doc_id", "gold_medication", "Prob_Medication", "pred_medication", "gold_lab"]
    assert tc.find_col(cols, "gold") == "gold_medication" and tc.find_col(cols, "prob") == "Prob_Medication"
    with pytest.raises(SystemExit):
        tc.find_col(cols + ["gold_Medication_2"], "gold")
    with pytest.raises(SystemExit):
        tc.find_col(["doc_id", "gold_lab"], "gold")


def frame():
    return pd.DataFrame({"gold_medication": [1, 1, 1, 0, 0, 0, 1, 0, 2],
                         "prob_medication": [0.9, 0.24, 0.18, 0.5, 0.06, 0.0599, 0.0, 0.12, 0.99]})


def test_bands_include_the_lower_edge_and_the_first_band_has_no_lower_bound():
    d = frame()
    gold, prob = d.gold_medication == 1, d.prob_medication
    edges = tc.band_edges(0.24, [0.18, 0.12, 0.06])
    assert edges == [0.0, 0.06, 0.12, 0.18, 0.24]
    assert tc.band_counts(gold, prob, edges) == [(0.0, 0.06, 1, 1), (0.06, 0.12, 0, 1), (0.12, 0.18, 0, 1), (0.18, 0.24, 1, 0)]
    assert tc.band_counts(gold, pd.Series([-0.5] * 9), edges)[0][2:] == (4, 5)   # below 0 still falls in the first band


def test_prediction_is_strictly_above_the_threshold_and_gold_is_exactly_one():
    d = frame()
    gold, prob = d.gold_medication == 1, d.prob_medication
    assert tc.at_threshold(gold, prob, 0.24) == (1, 2, 3)                       # 0.24 itself is not predicted; gold 2 is a negative
    assert tc.at_threshold(gold, prob, 0.18) == (2, 2, 2)
    assert tc.at_threshold(gold, prob, 2.0) == (0, 0, 4)


def test_threshold_report_lines():
    lines = list(tc.report_lines(frame(), 0.24, [0.18, 0.12, 0.06]))
    assert lines[0] == "rows 9, gold Medication 4, operating threshold 0.24 (prediction = prob > threshold)"
    assert lines[1].startswith("\nBAND (prob)") and lines[2] == "[0.00, 0.06)            1            1"
    assert lines[6].startswith("\nTHRESHOLD")
    assert lines[7] == "0.24           1     2     3   0.333     0.250   0.286   +0 / +0"
    assert lines[8] == "0.18           2     2     2   0.500     0.500   0.500   +1 / +0"
    assert len(lines) == 12 and lines[11].startswith("\nValidation numbers")
    high = list(tc.report_lines(frame(), 2.0, [0.18]))
    assert high[-3] == "2.00           0     0     4   nan     0.000   nan   +0 / +0"       # no prediction: undefined, printed as nan
    with pytest.raises(SystemExit):
        next(tc.report_lines(frame().rename(columns={"prob_medication": "score"}), 0.24, [0.18]))


def test_row_stats_line():
    sl = pd.DataFrame({"doc_id": [1, 1, 1, 2, 2, 9],
                       "sentence": ["['zorb',", "['a', 'b', 'c', 'd']", None, "['x']", " ".join(["w"] * 101), "['other']"]})
    assert row_stats.split_line("train", sl, {1, 2}) == "train | notes 2 | rows 5 | rows/note 2 | <=3 words 60.0% | >100 words 20.00% | max words 101"
    with pytest.raises(ZeroDivisionError):
        row_stats.split_line("val", sl, {77})
