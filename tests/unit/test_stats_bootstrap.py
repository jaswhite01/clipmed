"""Unit tests of clipmed.stats.bootstrap (needs numpy, pandas). Synthetic counts."""
import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from clipmed.stats import bootstrap as bs

NAMES = bs.model_names()


def test_model_names_order():
    assert NAMES[0] == "clip_test_dnote" and len(NAMES) == 16
    assert NAMES[1:6] == ["ctrl_%d_test" % s for s in bs.SEEDS]
    assert NAMES[6] == "treat_1337_test" and NAMES[11] == "treatB_1337_test"


def test_per_note_counts():
    df = pd.DataFrame({"doc_id":          [30, 30, 30, 10, 10, 20],
                       "gold_medication": [1, 1, 0, 0, 1, 0],
                       "pred_medication": [1, 0, 1, 1, 1, 0]})
    c = bs.per_note_counts(df)
    assert list(c.index) == [10, 20, 30]                      # sorted by note
    assert c.loc[10].tolist() == [1, 1, 0]
    assert c.loc[20].tolist() == [0, 0, 0]                    # a note without positives is kept
    assert c.loc[30].tolist() == [1, 1, 1]
    assert list(df.columns) == ["doc_id", "gold_medication", "pred_medication"]   # input untouched


def test_per_note_counts_rejects_other_values():
    df = pd.DataFrame({"doc_id": [1, 1], "gold_medication": [0, 2], "pred_medication": [0, 1]})
    with pytest.raises(AssertionError):
        bs.per_note_counts(df, "x")


def test_metrics_zero_denominators_are_zero():
    z = np.array([0])
    m = bs.metrics(z, z, z)
    assert m["F1"][0] == 0 and m["P"][0] == 0 and m["R"][0] == 0
    m = bs.metrics(np.array([2]), np.array([1]), np.array([1]))
    assert m["F1"][0] == 4 / 6 and m["P"][0] == 2 / 3 and m["R"][0] == 2 / 3


def frame(rows, index):
    return pd.DataFrame(rows, index=pd.Index(index, name="doc_id"), columns=bs.COUNT_COLS)


def test_stack_counts_checks():
    a = frame([[1, 0, 1], [0, 1, 0]], [1, 2])
    b = frame([[2, 0, 0], [0, 0, 0]], [1, 2])
    assert bs.stack_counts({"a": a, "b": b}, ["a", "b"]).shape == (2, 2, 3)
    other_notes = frame([[2, 0, 0], [0, 0, 0]], [1, 3])
    with pytest.raises(AssertionError, match="different notes"):
        bs.stack_counts({"a": a, "b": other_notes}, ["a", "b"])
    other_gold = frame([[2, 0, 1], [0, 0, 0]], [1, 2])
    with pytest.raises(AssertionError, match="gold positives differ"):
        bs.stack_counts({"a": a, "b": other_gold}, ["a", "b"])


def test_find_predictions_needs_exactly_one(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    with pytest.raises(AssertionError):
        bs.find_predictions(str(tmp_path), "m")
    (d / "test_predictions.csv").write_text("x\n")
    assert bs.find_predictions(str(tmp_path), "m").endswith("test_predictions.csv")
    (d / "val_predictions.csv").write_text("x\n")
    with pytest.raises(AssertionError):
        bs.find_predictions(str(tmp_path), "m")


def one_note(per_model):
    """(16, 1, 3) array from {name: (tp, fp, fn)}; other models get `default`."""
    return np.array([[per_model.get(n, per_model["default"])] for n in NAMES], dtype=np.int64)


def test_arm_value_is_mean_of_models_not_pooled():
    counts = {"default": (0, 0, 2), "ctrl_1337_test": (2, 0, 0)}
    lines = bs.report_lines(NAMES, one_note(counts), np.ones((1, 1), dtype=np.int64))
    control = [l for l in lines if l.startswith("control ")][0]
    assert control.startswith("control  0.2000")     # mean of 1, 0, 0, 0, 0; pooled F1 would be 0.3333


def test_identical_models_give_zero_differences():
    rng = np.random.RandomState(0)
    one = rng.randint(0, 4, size=(1, 9, 3))
    arr = np.repeat(one, 16, axis=0)
    lines = bs.run(arr, NAMES, n_boot=200, seed=1337)
    diffs = [l for l in lines if " - " in l and "[" in l]
    assert len(diffs) == 12
    for l in diffs:
        if l.startswith("control - released"):
            # The mean of five identical floats is not always bit-equal to the value, so this
            # line is zero only after rounding and a share > 0 is rounding noise.
            point, interval, _share = l.split("  ")
            assert point.endswith("0.0000"), l
            assert interval.replace("+", "").replace("-", "") == "[0.0000, 0.0000]", l
        else:
            assert l.endswith("+0.0000  [+0.0000, +0.0000]  0.000"), l


def test_report_shape_and_seed():
    rng = np.random.RandomState(1)
    arr = rng.randint(0, 4, size=(16, 9, 3))
    a = bs.run(arr, NAMES, n_boot=300, seed=1337)
    assert len(a) == 53
    assert a[0].startswith("notes 9 | models 16 | gold positives ")
    assert a[19] == "bootstrap: 300 resamples of notes, seed 1337, 95% percentile CI"
    assert a == bs.run(arr, NAMES, n_boot=300, seed=1337)
    assert a != bs.run(arr, NAMES, n_boot=300, seed=1338)


def test_boot_metrics_equal_explicit_resampling():
    rng = np.random.RandomState(2)
    arr = rng.randint(0, 4, size=(3, 5, 3))
    W = np.array([[5, 0, 0, 0, 0], [1, 1, 1, 1, 1], [0, 2, 0, 3, 0]])
    got = bs.boot_metrics(arr, W)
    for b, w in enumerate(W):
        idx = np.repeat(np.arange(5), w)
        tot = arr[:, idx, :].sum(axis=1)
        want = bs.metrics(tot[:, 0], tot[:, 1], tot[:, 2])
        for k in ("F1", "P", "R"):
            assert np.array_equal(got[k][b], want[k])


def test_count_table_round_trip(tmp_path):
    rng = np.random.RandomState(3)
    one_gold = rng.randint(0, 3, size=9)
    arr = np.zeros((16, 9, 3), dtype=np.int64)
    for m in range(16):
        tp = rng.randint(0, one_gold + 1)
        arr[m, :, 0], arr[m, :, 2], arr[m, :, 1] = tp, one_gold - tp, rng.randint(0, 3, size=9)
    path = str(tmp_path / "counts.csv")
    bs.write_count_table(path, NAMES, arr)
    names, back = bs.read_count_table(path)
    assert names == NAMES and np.array_equal(back, arr)
    text = open(path, encoding="utf-8").read()
    assert text.splitlines()[0] == "model,note_rank,tp,fp,fn"
    assert len(text.splitlines()) == 1 + 16 * 9
