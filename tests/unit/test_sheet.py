"""labeling/sheet.py: groups, sampling, context at note boundaries, repair, review list. stdlib only."""
import csv

import pytest

from clipmed.common.rowids import decode_excel_row_id
from clipmed.labeling import sheet as sh


# assign_group: every boundary

@pytest.mark.parametrize("p, predicted, hit, group", [
    (0.049999, False, False, None),          # not predicted, below 0.05: not sampled
    (0.05, False, False, "A_non"),
    (0.05, False, True, "A_hit"),
    (0.69, False, True, "A_hit"),
    (0.70, False, False, "A_non"),           # not predicted with p >= 0.70 lands in A, not C
    (0.99, False, True, "A_hit"),
    (0.01, True, False, "B_non"),            # predicted with a low probability (threshold below 0.05)
    (0.24, True, True, "B_hit"),
    (0.699999, True, False, "B_non"),
    (0.70, True, False, "C"),
    (0.70, True, True, "C"),
    (1.0, True, False, "C"),
])
def test_assign_group_boundaries(p, predicted, hit, group):
    assert sh.assign_group(p, predicted, hit) == group


def pred(doc, ix, p, d):
    return {"doc_id": str(doc), "sent_index": str(ix), "prob_medication": str(p), "pred_medication": str(d)}


def test_build_pools_reads_predicted_as_at_least_half():
    rows = [pred(1, 0, 0.3, 0), pred(1, 1, 0.3, 1), pred(1, 2, 0.3, "1.0"), pred(1, 3, 0.3, "0.5"),
            pred(1, 4, 0.9, 1), pred(1, 5, 0.01, 0)]
    pools, meta = sh.build_pools(rows, hit_keys={(1, 0), (1, 2)})
    assert pools == {"A_hit": [(1, 0)], "A_non": [], "B_hit": [(1, 2)], "B_non": [(1, 1), (1, 3)], "C": [(1, 4)]}
    assert meta[(1, 0)] == ("A_hit", 0.3, True) and meta[(1, 4)] == ("C", 0.9, False)
    assert (1, 5) not in meta


def test_quota_is_125_four_times_and_50():
    assert sh.QUOTA == {"A_hit": 125, "A_non": 125, "B_hit": 125, "B_non": 125, "C": 50}
    assert sum(sh.QUOTA.values()) == 550


# sampling

def pools_of(sizes):
    return {g: [(k, i) for i in range(n)] for k, (g, n) in enumerate(sizes.items())}


def test_a_pool_smaller_than_its_quota_is_taken_whole():
    pools = pools_of({"A_hit": 3, "A_non": 200, "B_hit": 0, "B_non": 125, "C": 60})
    chosen = sh.sample_sheet(pools)
    assert len(chosen) == 3 + 125 + 0 + 125 + 50 and len(set(chosen)) == len(chosen)
    assert sum(1 for k, _ in chosen if k == 0) == 3
    assert sh.pool_lines(pools) == ["A_hit  pool      3  sampled 3", "A_non  pool    200  sampled 125",
                                    "B_hit  pool      0  sampled 0", "B_non  pool    125  sampled 125",
                                    "C      pool     60  sampled 50"]


def test_sampling_is_seeded_and_does_not_depend_on_pool_order():
    pools = pools_of({"A_hit": 300, "A_non": 300, "B_hit": 300, "B_non": 300, "C": 300})
    a = sh.sample_sheet(pools)
    b = sh.sample_sheet({g: list(reversed(v)) for g, v in pools.items()})      # pools are sorted first
    assert a == b
    assert sh.sample_sheet(pools, seed_sample=1) != a


def test_sheet_order_is_shuffled_not_by_group():
    pools = pools_of({"A_hit": 300, "A_non": 300, "B_hit": 300, "B_non": 300, "C": 300})
    groups = [k for k, _ in sh.sample_sheet(pools)]
    assert groups != sorted(groups)
    assert sorted(set(groups[:50])) == [0, 1, 2, 3, 4]         # every group shows up early


def test_one_generator_runs_across_the_groups():
    """The draw for a later group depends on the earlier pools (their sizes move the generator)."""
    base = pools_of({"A_hit": 300, "A_non": 300, "B_hit": 300, "B_non": 300, "C": 300})
    other = dict(base, A_hit=[(0, i) for i in range(200)])
    c1 = sorted(k for k in sh.sample_sheet(base) if k[0] == 4)
    c2 = sorted(k for k in sh.sample_sheet(other) if k[0] == 4)
    assert c1 != c2


# context at note boundaries (same cases as the authors' loader test, different rule)

TEXT = {(7, i): "n7s%d" % i for i in range(5)}
S, E = "<DOC_START>", "<DOC_END>"


def ctx4(text, doc, ix):
    return [sh.context(text, doc, ix + o) for o in (-2, -1, 1, 2)]


def test_context_first_second_last_rows():
    assert ctx4(TEXT, 7, 0) == [S, S, "n7s1", "n7s2"]
    assert ctx4(TEXT, 7, 1) == [S, "n7s0", "n7s2", "n7s3"]
    assert ctx4(TEXT, 7, 3) == ["n7s1", "n7s2", "n7s4", E]
    assert ctx4(TEXT, 7, 4) == ["n7s2", "n7s3", E, E]


def test_context_with_a_gap_keeps_the_rows_that_exist():
    """Differs from the authors' loader: there the whole left side of the row after a gap is
    <DOC_END>; here only the missing index is."""
    text = {(7, 0): "n7s0", (7, 1): "n7s1", (7, 3): "n7s3", (7, 4): "n7s4"}
    assert ctx4(text, 7, 3) == ["n7s1", E, "n7s4", E]          # loader: [E, E, "n7s4", E]
    assert ctx4(text, 7, 1) == [S, "n7s0", E, "n7s3"]          # loader: [S, "n7s0", E, E]


def test_context_never_comes_from_another_note():
    """Differs from the authors' loader: lookup is by (note, index)."""
    text = {(7, 0): "n7s0", (7, 1): "n7s1", (8, 2): "n8s2", (8, 3): "n8s3"}
    assert ctx4(text, 7, 1) == [S, "n7s0", E, E]               # loader: [S, "n7s0", "n8s2", "n8s3"]
    assert ctx4(text, 8, 2) == [E, E, "n8s3", E]               # loader: ["n7s0", "n7s1", "n8s3", E]


def test_context_of_a_note_that_starts_late():
    text = {(7, 1): "n7s1", (7, 2): "n7s2", (9, 0): "n9s0"}
    assert ctx4(text, 7, 1) == [S, E, "n7s2", E]               # index 0 is missing: <DOC_END>, not the table's last row


# files

def test_sheet_has_no_score_group_or_pattern_column(tmp_path):
    text = dict(TEXT)
    meta = {(7, 2): ("B_hit", 0.31234567, True), (7, 0): ("C", 0.9, False)}
    sh.write_sheet_and_key(str(tmp_path), [(7, 2), (7, 0)], text, meta)
    raw = (tmp_path / "label_sheet.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")                                   # utf-8-sig, for Excel
    sheet_rows = list(csv.reader(open(str(tmp_path / "label_sheet.csv"), newline="", encoding="utf-8-sig")))
    assert sheet_rows[0] == ["row_id", "left2", "left1", "FOCUS", "right1", "right2", "medication", "unsure", "sub_intent", "notes"]
    assert sheet_rows[1] == ["7:2", "n7s0", "n7s1", "n7s2", "n7s3", "n7s4", "", "", "", ""]
    assert sheet_rows[2] == ["7:0", S, S, "n7s0", "n7s1", "n7s2", "", "", "", ""]
    assert not any(w in ",".join(sheet_rows[0]).lower() for w in ("prob", "group", "hit", "score"))
    assert not (tmp_path / "label_key.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    key_rows = list(csv.reader(open(str(tmp_path / "label_key.csv"), newline="", encoding="utf-8")))
    assert key_rows == [["row_id", "group", "prob_medication", "pattern_hit"], ["7:2", "B_hit", "0.3123", "1"], ["7:0", "C", "0.9000", "0"]]


# rebuild

def test_excel_id_decoding():
    assert decode_excel_row_id("12:34") == (12, 34)
    assert decode_excel_row_id("12_34") == (12, 34)
    assert decode_excel_row_id(" 12:34:00 ") == (12, 34)                    # Excel added seconds
    assert decode_excel_row_id("12:34:00 PM") == (12, 34)
    assert decode_excel_row_id("1:05 AM") == (1, 5)
    assert decode_excel_row_id("1/2/1900 3:04:00 AM") == (2 * 24 + 3, 4)    # date form: days since 1899-12-31, times 24
    assert decode_excel_row_id("1/2/1900 15:04") == (2 * 24 + 15, 4)
    assert decode_excel_row_id("zorb") is None and decode_excel_row_id("") is None


def old_row(row_id, focus, med="", unsure=""):
    return {"row_id": row_id, "left2": "x", "left1": "x", "FOCUS": focus, "right1": "x", "right2": "x",
            "medication": med, "unsure": unsure, "sub_intent": "", "notes": "kept"}


def test_rebuilt_rows_accept_a_damaged_id_or_damaged_text_but_not_both():
    keys = [(7, 1), (7, 2), (7, 3)]
    old = [old_row("7:01:00", "changed text", "1"),            # id still decodes
           old_row("garbage", " n7s2 ", "0", "1"),             # text still matches (spaces ignored)
           old_row("garbage", "changed text")]                 # neither
    new, unsafe = sh.rebuilt_rows(old, keys, TEXT)
    assert unsafe == [4]                                       # line number in the file (header is line 1)
    assert [r["row_id"] for r in new] == ["7_1", "7_2", "7_3"]
    assert new[0] == {"row_id": "7_1", "left2": S, "left1": "n7s0", "FOCUS": "n7s1", "right1": "n7s2", "right2": "n7s3",
                      "medication": "1", "unsure": "", "sub_intent": "", "notes": "kept"}
    assert new[1]["medication"] == "0" and new[1]["unsure"] == "1"


def test_swapped_rows_are_refused():
    keys = [(7, 1), (7, 2)]
    old = [old_row("7:2", "n7s2", "1"), old_row("7:1", "n7s1", "0")]         # two sheet rows swapped
    _, unsafe = sh.rebuilt_rows(old, keys, TEXT)
    assert unsafe == [2, 3]


def test_rebuilt_text_is_guarded_against_formulas():
    text = {(7, 0): "=zorb", (7, 1): "-flim", (7, 2): "quax"}
    new, unsafe = sh.rebuilt_rows([old_row("7:1", "-flim")], [(7, 1)], text)
    assert unsafe == []
    assert new[0]["left1"] == " =zorb" and new[0]["FOCUS"] == " -flim" and new[0]["right1"] == "quax"
    assert new[0]["left2"] == S                                # "<" is not guarded


# review list

def test_review_rows():
    rows = [{"row_id": "1_0", "unsure": "1", "medication": "", "FOCUS": "zorb"},
            {"row_id": "1_1", "unsure": "", "medication": "0", "FOCUS": "zorb Sig flim"},      # labeled 0, pattern
            {"row_id": "1_2", "unsure": "", "medication": "1", "FOCUS": "zorb sig flim"},      # labeled 1: not listed
            {"row_id": "1_3", "unsure": "", "medication": "0.0", "FOCUS": "zorb WARFARIN"},
            {"row_id": "1_4", "unsure": "", "medication": "0", "FOCUS": "zorb signal"},        # word boundary
            {"row_id": "1_5", "unsure": "1.0", "medication": "0", "FOCUS": "coumadin"},
            {"row_id": "1_6", "unsure": "note", "medication": "", "FOCUS": "sig"}]             # free text is not unsure
    assert sh.review_rows(rows) == (["1_0", "1_1", "1_3", "1_5"], 2)
