"""Characterization of the authors' threshold selection (binary_eval.balanced_f1, binary_eval.py:8-26).

The grid is np.arange(0, 1, .01)[1:], a score >= threshold is positive, and np.nanargmax picks the lowest
threshold among F1 ties. Synthetic scores. Needs sklearn and torch."""
import os
import warnings

import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")
np = pytest.importorskip("numpy")

import paths

paths.add_authors_path()
import binary_eval  # noqa: E402
import multilabel_eval  # noqa: E402

from clipmed.prediction.predict import apply_thresholds  # noqa: E402

GRID = np.arange(0, 1, .01)[1:]


def choose(scores, gold):
    s = np.array(scores, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # sklearn warns when nothing is predicted
        thresh, metrics = binary_eval.balanced_f1(np.stack((1 - s, s), axis=1), np.array(gold))
    return thresh, metrics


def test_grid_is_99_values_from_one_to_ninety_nine_hundredths():
    assert len(GRID) == 99
    assert GRID[0] == 0.01 and abs(GRID[-1] - 0.99) < 1e-12


def test_one_clear_optimum_is_returned():
    # only the grid value 0.34 separates the negative at 0.335 from the positive at 0.345
    thresh, metrics = choose([0.1, 0.335, 0.345, 0.9], [0, 0, 1, 1])
    assert thresh == GRID[33] and abs(thresh - 0.34) < 1e-12
    assert metrics["f1"] == 1.0 and metrics["prec"] == 1.0 and metrics["rec"] == 1.0


def test_a_tie_returns_the_lowest_threshold():
    # every grid value from 0.31 to 0.35 gives F1 = 1
    thresh, metrics = choose([0.1, 0.305, 0.355, 0.9], [0, 0, 1, 1])
    assert thresh == GRID[30] and abs(thresh - 0.31) < 1e-12
    assert metrics["f1"] == 1.0


def test_a_score_equal_to_a_grid_value_is_positive_when_selecting_but_not_when_applying():
    """Selection uses >=; prediction applies >."""
    g = GRID[23]
    scores = [float(np.nextafter(g, 0)), g]              # a negative just below g, a positive exactly at g
    thresh, metrics = choose(scores, [0, 1])
    assert thresh == g and metrics["f1"] == 1.0          # g counts the score at g as positive
    assert apply_thresholds(np.array(scores), np.array([g, g])) == [0, 0]   # applied with >: not predicted
    assert int(scores[1] >= thresh) == 1 and int(scores[1] > thresh) == 0


def test_the_returned_value_is_the_arange_float_not_always_the_literal():
    """The grid holds start + i * step. Some values are the two-decimal literal bit for bit
    (0.24 is), others are not (0.35 is 0.35000000000000003). A saved threshold is the grid float.
    Seen with numpy 1.21.6."""
    assert repr(float(GRID[23])) == "0.24" and GRID[23] == 0.24
    assert repr(float(GRID[34])) == "0.35000000000000003" and GRID[34] != 0.35
    not_literal = [i for i in range(99) if GRID[i] != float("%.2f" % ((i + 1) / 100))]
    assert 34 in not_literal and 23 not in not_literal and 0 < len(not_literal) < 99

    # the released thresholds file (the one tests/golden/test_g_thresholds.py pins): float64, and
    # every value is a grid value bit for bit, as this function would return it
    released = np.load(os.path.join(paths.CLIP, "clip_dnote_label_threshs.npy"))
    assert released.dtype == np.float64
    assert [int(np.argmin(abs(GRID - v))) for v in released] == [43, 30, 23, 16, 45, 34, 42]
    assert all(v == GRID[i] for v, i in zip(released, [43, 30, 23, 16, 45, 34, 42]))
    assert released[2] == 0.24                                # Medication: equal to the literal
    assert released[5] != 0.35 and repr(float(released[5])) == "0.35000000000000003"
    # selecting on scores that single out grid value 34 returns that float, not 0.35
    thresh, _ = choose([float(np.nextafter(GRID[34], 0)), float(GRID[34])], [0, 1])
    assert thresh == released[5] and thresh != 0.35


def test_a_float32_probability_can_equal_only_three_grid_thresholds():
    """Bears on >= when choosing and > when applying. The model gives float32
    probabilities and float32 -> float64 is exact, so `prob == threshold` needs a threshold that
    is itself a float32 value; on the grid only 0.25, 0.5 and 0.75. None of the seven released
    thresholds is one, so for the released model the two operators cannot differ on any row.
    A trained model can differ only on a label whose saved threshold is 0.25, 0.5 or 0.75."""
    representable = [i for i in range(99) if float(np.float32(GRID[i])) == float(GRID[i])]
    assert representable == [24, 49, 74]
    assert [float(GRID[i]) for i in representable] == [0.25, 0.5, 0.75]
    released = np.load(os.path.join(paths.CLIP, "clip_dnote_label_threshs.npy"))
    assert not any(float(np.float32(v)) == float(v) for v in released)


def test_all_negative_gold_returns_the_first_grid_value():
    thresh, metrics = choose([0.2, 0.5, 0.8], [0, 0, 0])
    assert thresh == GRID[0] == 0.01
    assert metrics["f1"] == 0.0
    assert metrics["auc"] == 0                             # roc_auc_score fails with one class; the code sets 0


def test_balance_each_label_returns_one_such_threshold_per_label():
    rng = np.random.RandomState(4)
    y = (rng.rand(60, 7) < 0.3).astype(int)
    scores = np.clip(0.55 * y + 0.5 * rng.rand(60, 7), 0, 0.999)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = multilabel_eval.balance_each_label(scores, y, get_high_prec_thresh=False)
        each = [choose(scores[:, j], y[:, j])[0] for j in range(7)]
    label_threshs = out[1]
    assert len(label_threshs) == 7 and list(label_threshs) == each
