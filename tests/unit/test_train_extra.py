"""labeling/train_extra.py: which rows are added to the training file. stdlib only."""
import ast

from clipmed.common.labels import MED_LABEL, OFFSET
from clipmed.labeling import train_extra as te


def sheet(*cells):
    """cells: (row_id, medication, unsure)."""
    return [{"row_id": r, "medication": m, "unsure": u} for r, m, u in cells]


def note(doc, n):
    return {(doc, i): "zorb%d_%d" % (doc, i) for i in range(n)}


def notes(*parts):
    out = {}
    for doc, n in parts:
        out.update(note(doc, n))
    return out


def test_sheet_labels_unsure_and_blank():
    labeled, n_unsure, n_blank = te.read_sheet_labels(sheet(
        ("5:1", "1", ""), ("5:2", "0", ""), ("5:3", "1.0", " "), ("5:4", " 0.0 ", ""),
        ("5:5", "1", "1"), ("5:6", "", "1.0"),                 # unsure wins over a label
        ("5:7", "", ""), ("5:8", "yes", ""), ("5:9", "2", ""),  # not a label: counted as not yet labeled
        ("5:10", "1", "see note"),                              # free text in unsure is not unsure
    ))
    assert labeled == {(5, 1): 1, (5, 2): 0, (5, 3): 1, (5, 4): 0, (5, 10): 1}
    assert (n_unsure, n_blank) == (2, 3)


def test_row_ids_with_colon_or_underscore():
    labeled, _, _ = te.read_sheet_labels(sheet(("12:3", "1", ""), ("12_4", "0", "")))
    assert labeled == {(12, 3): 1, (12, 4): 0}


def test_a_repeated_row_id_keeps_the_last_label():
    labeled, _, _ = te.read_sheet_labels(sheet(("5:1", "1", ""), ("5:1", "0", "")))
    assert labeled == {(5, 1): 0}


def test_hand_worked_case_four_labeled_seven_context():
    """Two notes of 10 rows; labeled 1:4, 1:5 (neighbors overlap), 1:9 (note
    end), 2:0 (note start). Context: 1:2, 1:3, 1:6, 1:7, 1:8 (1:7 shared), 2:1, 2:2 = 7."""
    rows = notes((1, 10), (2, 10))
    labeled = {(1, 4): 1, (1, 5): 0, (1, 9): 0, (2, 0): 1}
    extra = te.build_extra(labeled, rows)
    assert len(extra) == 11
    keys = [(d - OFFSET, i) for d, i, _, _ in extra]
    assert keys == sorted(keys) and len(set(keys)) == 11
    cells = {k: ast.literal_eval(l) for k, (_, _, _, l) in zip(keys, extra)}
    assert cells[(1, 4)] == ["MEDONLY", MED_LABEL] and cells[(2, 0)] == ["MEDONLY", MED_LABEL]
    assert cells[(1, 5)] == ["MEDONLY"] and cells[(1, 9)] == ["MEDONLY"]
    context = sorted(k for k, v in cells.items() if v == ["UNLABELED"])
    assert context == [(1, 2), (1, 3), (1, 6), (1, 7), (1, 8), (2, 1), (2, 2)]
    assert all(d >= OFFSET for d, _, _, _ in extra)
    assert [s for _, _, s, _ in extra][:2] == ["zorb1_2", "zorb1_3"]


def test_a_labeled_row_that_is_also_a_neighbor_stays_labeled():
    extra = te.build_extra({(1, 4): 1, (1, 5): 0}, note(1, 10))
    cells = {(d - OFFSET, i): l for d, i, _, l in extra}
    assert cells[(1, 5)] == repr(["MEDONLY"]) and cells[(1, 4)] == repr(["MEDONLY", MED_LABEL])


def test_context_does_not_cross_into_another_note_or_past_its_ends():
    rows = notes((1, 3), (2, 3))
    assert te.context_keys({(1, 2): 1}, rows) == {(1, 0), (1, 1), (1, 2)}
    assert te.context_keys({(2, 0): 1}, rows) == {(2, 0), (2, 1), (2, 2)}


def test_missing_neighbors_are_skipped():
    rows = {(1, 0): "a", (1, 1): "b", (1, 3): "c"}                       # 1:2 does not exist
    assert te.context_keys({(1, 1): 0}, rows) == {(1, 0), (1, 1), (1, 3)}


def test_unsure_and_blank_rows_add_no_context():
    labeled, _, _ = te.read_sheet_labels(sheet(("1:5", "1", "1"), ("1:7", "", "")))
    assert te.build_extra(labeled, note(1, 10)) == []


def test_the_three_cells_are_the_ones_the_labeler_reads():
    extra = te.build_extra({(1, 0): 1, (1, 1): 0}, note(1, 3))
    assert [l for _, _, _, l in extra] == ["['MEDONLY', 'I-Medication-related followups']", "['MEDONLY']", "['UNLABELED']"]


def test_offset_is_one_million():
    assert OFFSET == 1000000
    assert te.build_extra({(59637, 0): 1}, {(59637, 0): "a"})[0][0] == 1059637


def test_arithmetic_of_the_paper_counts():
    """labeled + context-only = added rows; CLIP training rows + added = merged."""
    assert 154 + 91 == 245 and 245 + 925 == 1170 and 76654 + 1170 == 77824
    assert 165 + 122 == 287 and 287 + 1090 == 1377 and 76654 + 1377 == 78031
