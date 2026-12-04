"""Unit tests of clipmed.scoring (needs pandas). Synthetic rows only."""
import io
import json
import os

import pytest

pd = pytest.importorskip("pandas")

import synth
from clipmed.common.labels import ETUDE_ATTR, LABEL_COLS
from clipmed.scoring import etude_export as ex
from clipmed.scoring import follow_labels as fl
from clipmed.scoring import recount as rc


def table(rows):
    """rows: [(doc, ix, {gold labels}, {pred labels})] -> DataFrame in the predictions format."""
    out = []
    for doc, ix, gold, pred in rows:
        r = {"doc_id": doc, "sent_index": ix}
        for l in LABEL_COLS:
            r["gold_" + l] = int(l in gold)
            r["pred_" + l] = int(l in pred)
        out.append(r)
    return pd.DataFrame(out)


ROWS = [(7, 0, set(), set()),
        (7, 1, {"medication"}, {"medication"}),
        (7, 2, set(), {"lab"}),                         # only a predicted label
        (7, 3, {"patient_instructions"}, set()),        # only a gold label
        (9, 0, set(), set()),
        (9, 1, set(), set())]


def test_select_rows_union_and_all():
    df = table(ROWS)
    assert list(ex.select_rows(df, "union")["sent_index"]) == [1, 2, 3]
    assert len(ex.select_rows(df, "all")) == 6


def test_build_tree_attributes_and_no_text():
    df = table(ROWS)
    rows = df[df.doc_id == 7].iloc[1:]
    for side, true_attrs in (("gold", [["Medication"], [], ["Patient_Instructions"]]),
                             ("pred", [["Medication"], ["Lab"], []])):
        root = ex.build_tree(rows, side).getroot()
        assert root.tag == "ClipNote" and [c.tag for c in root] == ["TAGS"]
        els = list(root.iter("SENTENCE"))
        assert [(e.get("start"), e.get("end")) for e in els] == [("1", "2"), ("2", "3"), ("3", "4")]
        for e, want in zip(els, true_attrs):
            assert list(e.attrib) == ["start", "end"] + [ETUDE_ATTR[l] for l in LABEL_COLS]
            assert [a for a in ETUDE_ATTR.values() if e.get(a) == "true"] == want
            assert e.text is None and e.tail is None       # no text anywhere


def test_export_writes_both_sides_for_every_note(tmp_path):
    pred = str(tmp_path / "p.csv")
    df = table(ROWS)
    df["model_input"] = "zorb flim"
    df.to_csv(pred, index=False)
    for mode, written in (("union", 3), ("all", 6)):
        out = str(tmp_path / mode)
        m = ex.export(pred, out, mode)
        assert m == {"mode": mode, "notes": 2, "rows_total": 6, "rows_written": written}
        assert json.load(open(os.path.join(out, "export_manifest.json"))) == m
        for folder in ("reference", "system"):
            assert sorted(os.listdir(os.path.join(out, folder))) == ["7.xml", "9.xml"]   # note 9 has no label: empty file, still written
            text = open(os.path.join(out, folder, "7.xml"), encoding="utf-8").read()
            assert "zorb" not in text and text.count("<SENTENCE") == (3 if mode == "union" else 4)
    m = ex.export(pred, str(tmp_path / "one"), "union", max_notes=1)
    assert m["notes"] == 1 and m["rows_total"] == 4


def pivot(counts, omit=(), change=None):
    buf = io.StringIO()
    path = None
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as f:
        path = f.name
    synth.write_etude_tsv(path, counts, omit=omit, change=change)
    e = rc.read_etude_pivot(path)
    os.remove(path)
    return e


COUNTS = {"imaging": (1, 0, 0), "appointment": (2, 0, 0), "medication": (1, 0, 2), "procedure": (1, 0, 0),
          "lab": (3, 2, 0), "patient_instructions": (1, 3, 0), "other": (0, 0, 2)}


def frame_from_counts(counts):
    rows, ix = [], 0
    for l, (tp, fp, fn) in counts.items():
        for n, gold, pred in ((tp, {l}, {l}), (fp, set(), {l}), (fn, {l}, set())):
            for _ in range(n):
                rows.append((1, ix, gold, pred))
                ix += 1
    return table(rows)


def test_direct_counts():
    d = frame_from_counts(COUNTS)
    got = rc.direct_counts(d)
    assert {l: (c["TP"], c["FP"], c["FN"]) for l, c in got.items()} == COUNTS


def test_compare_match_missing_and_changed():
    d = frame_from_counts(COUNTS)
    ok, lines = rc.compare(d, pivot(COUNTS))
    assert ok and len(lines) == 7 and all(l.endswith(" match") for l in lines)
    assert lines[2] == "medication {'TP': 1, 'FP': 0, 'FN': 2} {'TP': 1, 'FP': 0, 'FN': 2} match"
    ok, lines = rc.compare(d, pivot(COUNTS, omit=("lab",)))
    assert not ok and lines[4] == "lab Missing in ETUDE output"
    ok, lines = rc.compare(d, pivot(COUNTS, change={"medication": 1}))
    assert not ok and lines[2].endswith(" DIFF") and sum(l.endswith(" match") for l in lines) == 6
    with pytest.raises(KeyError):
        rc.micro(pivot(COUNTS, omit=("lab",)))            # as in the script: the summary needs all seven


def test_micro_and_macro_with_an_undefined_f1():
    # the counts of numbers/compare.txt
    e = pivot(COUNTS)
    assert rc.micro(e) == (9 / 14, 9 / 13, 2 * (9 / 14) * (9 / 13) / (9 / 14 + 9 / 13))
    n_undefined, mean = rc.macro_f1(e)
    assert n_undefined == 1                                # "other": no true positive, F1 undefined
    assert abs(mean - 0.775) < 1e-12                       # mean over the six defined labels


def test_follow_labels_label_table():
    assert fl.LABELS[2] == ("I-Medication-related followups", "medication", "Medication")
    assert fl.LABELS[5] == ("I-Case-specific instructions for patient", "patient_instructions", "Patient_Instructions")
    assert len(fl.LABELS) == 7
