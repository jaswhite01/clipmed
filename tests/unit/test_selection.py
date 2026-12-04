"""selection/filter.py and selection/bands.py on invented sentences. stdlib only."""
import pytest

from clipmed.common.patterns import NINE_PATTERNS
from clipmed.selection import bands, filter as flt


def row(sentence, doc="7", ix="0", **more):
    r = {"doc_id": doc, "sent_index": ix, "sentence": sentence}
    r.update(more)
    return r


ONE_PER_PATTERN = [
    ("duration", "zorb flim for 3 days"),
    ("x_duration", "quax x 5 wks"),
    ("until", "tavi until mepo"),
    ("restart", "resume drun"),
    ("taper", "silk tapering vorn"),
    ("stop_hold", "plet held yim"),
    ("start", "began zorb"),
    ("dose_change", "titrated quax"),
    ("take_dose", "take zorb 5 mg"),
]


def test_one_sentence_per_pattern_covers_all_nine():
    assert [k for k, _ in ONE_PER_PATTERN] == list(NINE_PATTERNS)


@pytest.mark.parametrize("name,sentence", ONE_PER_PATTERN)
def test_each_pattern_alone(name, sentence):
    out, counts, totals = flt.filter_rows([row(sentence)])
    assert out == [["7", "0", sentence, name]]
    assert counts == {k: int(k == name) for k in NINE_PATTERNS}
    assert totals == {"rows": 1, "any": 1, "multi": 0, "short_hit": int(len(sentence.split()) <= 3)}


def test_case_is_ignored_and_d_slash_c_counts_as_stop_hold():
    out, _, _ = flt.filter_rows([row("Zorb UNTIL Flim"), row("zorb d/c flim"), row("zorb D/C")])
    assert [r[3] for r in out] == ["until", "stop_hold", "stop_hold"]            # d/c is not told apart from discharge


def test_word_boundaries():
    out, counts, totals = flt.filter_rows([row("restarted zorb"), row("zorb starts flim"), row("untilx zorb"), row("zorb flim")])
    assert [r[3] for r in out] == ["restart"]                                    # "restarted" is not "started"; "starts" is no listed form
    assert totals == {"rows": 4, "any": 1, "multi": 0, "short_hit": 1}


def test_several_patterns_are_joined_in_dictionary_order():
    out, counts, totals = flt.filter_rows([row("stop zorb until flim quax"), row("zorb"), row("take 2 tablets for 3 days")])
    assert [r[3] for r in out] == ["until,stop_hold", "duration,take_dose"]
    assert totals == {"rows": 3, "any": 2, "multi": 2, "short_hit": 0}
    assert counts["until"] == counts["stop_hold"] == counts["duration"] == counts["take_dose"] == 1


def test_only_the_focus_sentence_is_matched():
    out, _, totals = flt.filter_rows([row("zorb flim", tokens="['until']", left1="stop taper", flags="start")])
    assert out == [] and totals["any"] == 0


def test_short_hits_are_those_with_at_most_three_words():
    _, _, totals = flt.filter_rows([row("until"), row("zorb until flim"), row("zorb until flim quax")])
    assert totals["short_hit"] == 2


def test_output_keeps_the_id_cells_as_read():
    out, _, _ = flt.filter_rows([row("until", doc="007", ix="03")])
    assert out[0][:2] == ["007", "03"]


def test_report_lines_format_and_no_rows():
    _, counts, totals = flt.filter_rows([row("until"), row("zorb"), row("stop until"), row("flim")])
    lines = list(flt.report_lines(counts, totals))
    assert lines[0] == "rows 4" and len(lines) == 11
    assert lines[3] == "until              2  (50.00%)"
    assert lines[6] == "stop_hold          1  (25.00%)"
    assert lines[10] == "ANY                2  (50.00%) | with 2+ patterns 1 | hits with <=3 words 2"
    counts, totals = flt.new_tally()
    gen = flt.report_lines(counts, totals)
    assert next(gen) == "rows 0"
    with pytest.raises(ZeroDivisionError):
        next(gen)


# bands

@pytest.mark.parametrize("p,i", [
    (0.0, 0), (0.0099, 0), (0.01, 1), (0.05, 2), (0.0999, 2), (0.10, 3), (0.15, 4), (0.20, 5), (0.30, 6),
    (0.40, 7), (0.4999, 7), (0.50, 8), (0.6999, 8), (0.70, 9), (0.99, 9), (1.0, 9),
])
def test_band_edges_lower_bound_included(p, i):
    assert bands.band_index(p) == i


def test_values_outside_every_band():
    assert bands.band_index(-0.001) is None and bands.band_index(1.0001) is None and bands.band_index(float("nan")) is None


def pred(doc, ix, p, yes):
    return {"doc_id": doc, "sent_index": ix, "prob_medication": p, "pred_medication": yes}


def test_count_bands():
    hit = {("1", "0"), ("1", "2"), ("2", "0")}
    rows = [pred("1", "0", "0.005", "0"), pred("1", "1", "0.3", "1.0"), pred("1", "2", "0.35", "0"),
            pred("2", "0", "1.0", "1"), pred("2", "1", "1.5", "1"), pred("2", "2", "0.5", "0.5")]
    b, n = bands.count_bands(rows, hit)
    assert n == 6                                                   # the row at 1.5 is in the total, in no band
    assert sum(x["rows"] for x in b) == 5
    assert b[0] == {"rows": 1, "pred": 0, "pat": 1}
    assert b[6] == {"rows": 2, "pred": 1, "pat": 1}
    assert b[8] == {"rows": 1, "pred": 1, "pat": 0}                  # predicted means the cell is at least 0.5
    assert b[9] == {"rows": 1, "pred": 1, "pat": 1}


def test_keys_are_compared_as_strings():
    b, _ = bands.count_bands([pred("01", "0", "0.3", "0"), pred("1", "0.0", "0.3", "0"), pred("1", "0", "0.3", "0")], {("1", "0")})
    assert b[6] == {"rows": 3, "pred": 0, "pat": 1}                  # "01" and "0.0" do not match "1" and "0"


def test_band_report_lines():
    b, n = bands.count_bands([pred("1", "0", "0.72", "1")], {("1", "0")})
    lines = bands.report_lines(b, n)
    assert lines[0] == "rows 1" and len(lines) == 12
    assert lines[1] == "prob band         rows   pred=1  pattern hit"
    assert lines[2] == "0.00-0.01           0        0            0"
    assert lines[11] == "0.70-1.00           1        1            1"   # the last edge 1.0001 is printed as 1.00
