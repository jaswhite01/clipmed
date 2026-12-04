"""prediction/predict.py: the parts that need no model. pandas and numpy only
(the last test uses torch for a fake model and is skipped without it)."""
import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from clipmed.common.labels import LABEL2ABBREV, LABEL_COLS, LABEL_TYPES
from clipmed.prediction import predict as pr


def write(tmp_path, rows, ids):
    sent, idf = str(tmp_path / "s.csv"), str(tmp_path / "ids.csv")
    pd.DataFrame(rows, columns=["doc_id", "sent_index", "sentence", "labels"]).to_csv(sent, index=False)
    with open(idf, "w") as f:
        f.write("".join("%s\n" % i for i in ids))
    return sent, idf


ROWS = [(30, 1, "['zorb']", "[]"), (10, 1, "['flim']", "[]"), (30, 0, "['quax']", "[]"),
        (20, 0, "['tavi']", "[]"), (10, 0, "['mepo']", "[]")]


def test_load_split_keeps_the_listed_notes_sorted(tmp_path):
    ids, df = pr.load_split(*write(tmp_path, ROWS, [30, 10]))
    assert ids.tolist() == [30, 10]                                       # file order, not sorted
    assert list(zip(df.doc_id, df.sent_index)) == [(10, 0), (10, 1), (30, 0), (30, 1)]
    assert df.index.tolist() == [0, 1, 2, 3]
    assert df.columns.tolist() == ["doc_id", "sent_index", "sentence", "labels"]


def test_load_split_stops_on_duplicate_ids(tmp_path):
    with pytest.raises(AssertionError, match="duplicate IDs in the split file"):
        pr.load_split(*write(tmp_path, ROWS, [30, 10, 30]))


def test_load_split_stops_on_an_id_without_rows(tmp_path):
    with pytest.raises(AssertionError, match="2 IDs not found in the sentence file"):
        pr.load_split(*write(tmp_path, ROWS, [30, 77, 78]))


def test_load_split_stops_on_duplicate_rows(tmp_path):
    with pytest.raises(AssertionError, match=r"1 duplicated \(doc_id, sent_index\) rows"):
        pr.load_split(*write(tmp_path, ROWS + [(10, 1, "['drun']", "[]")], [10]))


def test_load_split_reads_the_first_line_of_the_id_file_as_an_id(tmp_path):
    """No header row is expected: a header line makes the cast to int fail."""
    sent, idf = write(tmp_path, ROWS, ["doc_id", 10])
    with pytest.raises(ValueError):
        pr.load_split(sent, idf)


def test_label_names_are_the_prediction_columns():
    assert pr.label_names(LABEL_TYPES, LABEL2ABBREV) == LABEL_COLS


def test_apply_thresholds_is_strict():
    """A probability equal to its threshold is not predicted."""
    thr = np.array([0.5, 0.25, 0.24])
    assert pr.apply_thresholds(np.array([0.5, 0.25, 0.24]), thr) == [0, 0, 0]
    assert pr.apply_thresholds(np.array([0.5000001, 0.2499999, 0.9]), thr) == [1, 0, 1]
    out = pr.apply_thresholds(np.array([0.6, 0.1, 0.3], dtype=np.float32), thr)
    assert out == [1, 0, 1] and all(type(v) is int for v in out)


def test_apply_thresholds_compares_float32_probabilities_with_float64_thresholds():
    """The model gives float32; the thresholds file holds float64. float32(0.24) is below 0.24
    and float32(0.31) is above 0.31, so the nearest float32 of a threshold can fall on either side."""
    thr = np.array([0.24, 0.31])
    probs = np.array([0.24, 0.31], dtype=np.float32)
    assert float(probs[0]) < 0.24 and float(probs[1]) > 0.31
    assert pr.apply_thresholds(probs, thr) == [0, 1]


def test_index_stats_counts_gaps_and_late_starts():
    df = pd.DataFrame({"doc_id": [1, 1, 1, 2, 2, 3, 3, 3],
                       "sent_index": [0, 1, 2, 1, 2, 0, 2, 3],
                       "sentence": ["a"] * 8})
    assert pr.index_stats(df) == (1, 1)                 # note 3 has a gap; note 2 starts at 1
    df.loc[1, "sentence"] = None                        # a dropped row makes a gap in note 1
    assert pr.index_stats(df) == (2, 1)
    df.loc[0, "sentence"] = None                        # now note 1 starts at 2 and has no gap
    assert pr.index_stats(df) == (1, 2)


def test_score_split_rows_and_limit():
    torch = pytest.importorskip("torch")
    logits = [[5.0, -5.0, 0.0, 5.0, -5.0, 5.0, -5.0], [-5.0] * 7, [5.0] * 7]

    class FakeModel:
        def __call__(self, input_ids):
            return None, torch.tensor([logits[int(input_ids[0])]])

    loader = [{"input_ids": torch.tensor([k]), "labels": torch.tensor([[1.0, 0, 0, 0, 0, 0, 1.0]]),
               "doc_ids": [40 + k], "sent_ixs": [k], "sentences": ["zorb [SEP] flim %d" % k]} for k in range(3)]
    thr = np.array([0.5] * 7)
    out = pr.score_split(FakeModel(), loader, thr, LABEL_COLS, "cpu", lambda x: {"input_ids": x["input_ids"]})
    assert out.columns.tolist() == (["doc_id", "sent_index"]
                                    + [p + c for c in LABEL_COLS for p in ("gold_", "prob_", "pred_")] + ["model_input"])
    assert out["doc_id"].tolist() == [40, 41, 42] and out["sent_index"].tolist() == [0, 1, 2]
    assert out[["pred_" + c for c in LABEL_COLS]].values.tolist() == [[1, 0, 0, 1, 0, 1, 0], [0] * 7, [1] * 7]
    assert out["pred_medication"].tolist() == [0, 0, 1]                  # logit 0 gives 0.5, not above 0.5
    assert out["prob_medication"].tolist()[0] == 0.5
    assert out["gold_imaging"].tolist() == [1, 1, 1] and out["gold_medication"].tolist() == [0, 0, 0]
    limited = pr.score_split(FakeModel(), loader, thr, LABEL_COLS, "cpu", lambda x: {"input_ids": x["input_ids"]}, limit=2)
    assert len(limited) == 2
