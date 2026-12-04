"""labeling/calib.py: drawing the calibration rows, the sheet, the agreement numbers. stdlib only."""
import csv
import random

import pytest

from clipmed.common.labels import MED_LABEL
from clipmed.labeling import calib


def table(n_notes=4, per_note=40):
    """Invented rows: every third row has the Medication label, every second other row holds "mg"."""
    text, gold = {}, {}
    for d in range(n_notes):
        for i in range(per_note):
            gold[(d, i)] = i % 3 == 0
            text[(d, i)] = "zorb %d flim %d%s" % (d, i, " mg" if i % 2 else "")
    return text, gold


def test_pools_are_sorted_and_negatives_need_a_medication_like_word():
    text, gold = table()
    pos, neg = calib.pools(text, gold)
    assert pos == sorted(k for k in text if k[1] % 3 == 0)
    assert neg == sorted(k for k in text if k[1] % 3 and k[1] % 2)
    assert calib.MEDLIKE.search("zorb MG") and calib.MEDLIKE.search("flim Tablets") and not calib.MEDLIKE.search("zorb mgx doser")


def test_draw_is_30_and_30_seeded_and_independent_of_input_order():
    text, gold = table()
    chosen = calib.draw_calibration(text, gold)
    assert len(chosen) == 60 == len(set(chosen))
    assert sum(gold[k] for k in chosen) == 30
    keys = list(text)
    random.Random(5).shuffle(keys)
    assert calib.draw_calibration({k: text[k] for k in keys}, gold) == chosen
    assert calib.draw_calibration(text, gold, seed_sample=1) != chosen


def test_one_generator_draws_positives_then_negatives_and_a_second_one_shuffles():
    text, gold = table()
    pos, neg = calib.pools(text, gold)
    rng = random.Random(1337)
    expected = rng.sample(pos, 30) + rng.sample(neg, 30)
    random.Random(1338).shuffle(expected)
    chosen = calib.draw_calibration(text, gold)
    assert chosen == expected
    assert [gold[k] for k in chosen] != [True] * 30 + [False] * 30           # the sheet order does not show the group


def test_a_pool_smaller_than_30_stops_the_draw():
    text, gold = table(n_notes=1)
    with pytest.raises(ValueError):
        calib.draw_calibration(text, gold)
    assert len(calib.draw_calibration(text, gold, n_each=5)) == 10


def test_context_is_looked_up_by_note_and_index():
    # Same boundary cases as tests/characterization/test_context_boundaries.py. The authors' loader takes
    # neighbors by table position and can cross a note boundary; this helper cannot.
    text = {(1, 0): "a", (1, 1): "b", (1, 2): "c", (2, 3): "late", (2, 4): "x", (2, 6): "gap"}
    ctx4 = lambda d, i: [calib.context(text, d, i + o) for o in (-2, -1, 1, 2)]
    assert ctx4(1, 0) == ["<DOC_START>", "<DOC_START>", "b", "c"]
    assert ctx4(1, 1) == ["<DOC_START>", "a", "c", "<DOC_END>"]
    assert ctx4(1, 2) == ["a", "b", "<DOC_END>", "<DOC_END>"]                  # note 2 follows in the table: not used
    assert ctx4(2, 3) == ["<DOC_END>", "<DOC_END>", "x", "<DOC_END>"]          # a note that starts late: missing left rows read DOC_END
    assert ctx4(2, 4) == ["<DOC_END>", "late", "<DOC_END>", "gap"]             # a gap blanks only the missing index


def test_sheet_has_no_gold_column_and_the_key_has(tmp_path):
    text = {(1, 0): "-zorb", (1, 1): "flim mg", (1, 2): "=quax"}
    gold = {(1, 0): False, (1, 1): True, (1, 2): False}
    calib.write_calib(str(tmp_path), [(1, 1), (1, 0)], text, gold)
    raw = (tmp_path / "calib_sheet.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and not (tmp_path / "calib_key.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    sheet = list(csv.reader(open(str(tmp_path / "calib_sheet.csv"), newline="", encoding="utf-8-sig")))
    assert sheet[0] == calib.SHEET_HEADER and "gold" not in sheet[0] and "labels" not in sheet[0]
    assert sheet[1] == ["c1", "<DOC_START>", " -zorb", "flim mg", " =quax", "<DOC_END>", "", "", "", ""]   # formula guard on text
    assert sheet[2] == ["c2", "<DOC_START>", "<DOC_START>", " -zorb", "flim mg", " =quax", "", "", "", ""]
    assert MED_LABEL not in raw.decode("utf-8-sig")
    assert list(csv.reader(open(str(tmp_path / "calib_key.csv"), newline="", encoding="utf-8"))) == [["row_id", "gold"], ["c1", "1"], ["c2", "0"]]


def test_read_train_joins_tokens_and_tests_the_label_as_a_substring(tmp_path):
    p = tmp_path / "train.csv"
    with open(str(p), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "sent_index", "sentence", "labels"])
        w.writerow([3, 0, repr(["zorb", "5", "mg"]), repr([MED_LABEL, "I-Lab-related followup"])])
        w.writerow([3, 1, repr(["flim", 7]), "[]"])
    text, gold = calib.read_train(str(p))
    assert text == {(3, 0): "zorb 5 mg", (3, 1): "flim 7"} and gold == {(3, 0): True, (3, 1): False}


def sheet_row(rid, med, unsure=""):
    return {"row_id": rid, "medication": med, "unsure": unsure}


def test_score_sheet_counts_and_skips():
    gold = {"c1": 1, "c2": 1, "c3": 0, "c4": 0, "c5": 1, "c6": 0, "c7": 1}
    rows = [sheet_row(" c1 ", " 1 "), sheet_row("c2", "0.0"), sheet_row("c3", "1.0"), sheet_row("c4", "0"),
            sheet_row("c5", "1", "1"), sheet_row("c6", "0", "1.0"),          # unsure wins over the label
            sheet_row("c7", ""), sheet_row("c7", "yes"), sheet_row("c7", "1", "x")]   # blank and "yes" skipped silently; unsure "x" is not unsure
    assert calib.score_sheet(rows, gold) == (2, 1, 1, 1, 2)
    with pytest.raises(KeyError):
        calib.score_sheet([sheet_row("c99", "1")], gold)
    assert calib.score_sheet([sheet_row("c99", "")], gold) == (0, 0, 0, 0, 0)    # a blank row is never looked up


def test_agreement_on_hand_tables():
    po, kappa, p, r = calib.agreement(20, 6, 5, 17)
    assert po == 37 / 48
    pe = (26 * 25 + 22 * 23) / (48 * 48)
    assert kappa == (po - pe) / (1 - pe) and abs(kappa - 0.5401) < 1e-4
    assert (p, r) == (20 / 26, 20 / 25)
    assert calib.agreement(2, 0, 0, 2)[:2] == (1.0, 1.0)
    assert calib.agreement(1, 1, 1, 1)[:2] == (0.5, 0.0)
    assert calib.agreement(0, 0, 2, 2)[2:] == (0.0, 0.0)                      # no predicted positive: precision 0, not an error


def test_agreement_is_undefined_without_rows_or_with_one_class_only():
    with pytest.raises(ZeroDivisionError):
        calib.observed_expected(0, 0, 0, 0)
    assert calib.observed_expected(3, 0, 0, 0) == (1.0, 1.0)
    with pytest.raises(ZeroDivisionError):
        calib.agreement(3, 0, 0, 0)                                          # chance agreement 1: kappa is 0 / 0
