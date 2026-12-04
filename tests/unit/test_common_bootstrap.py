"""Unit tests of clipmed.common.bootstrap (needs numpy)."""
import pytest

np = pytest.importorskip("numpy")

from clipmed.common.bootstrap import SCHEMES, note_weights, percentile_ci


@pytest.mark.parametrize("scheme", SCHEMES)
def test_shape_row_sums_and_determinism(scheme):
    W = note_weights(7, 50, 1338, scheme)
    assert W.shape == (50, 7)
    assert (W.sum(axis=1) == 7).all() and (W >= 0).all()
    assert np.array_equal(W, note_weights(7, 50, 1338, scheme))
    assert not np.array_equal(W, note_weights(7, 50, 1339, scheme))


def test_schemes_are_the_calls_of_the_scripts():
    n, b = 6, 20
    assert np.array_equal(note_weights(n, b, 1337, "generator_multinomial"),
                          np.random.default_rng(1337).multinomial(n, np.full(n, 1.0 / n), size=b))
    W = note_weights(n, b, 1338, "randomstate_multinomial")
    assert W.dtype == float
    assert np.array_equal(W, np.random.RandomState(1338).multinomial(n, [1.0 / n] * n, size=b).astype(float))


def test_schemes_differ_from_each_other():
    a = note_weights(9, 30, 1338, "generator_multinomial")
    b = note_weights(9, 30, 1338, "randomstate_multinomial")
    c = note_weights(9, 30, 1338, "randomstate_randint")
    assert not np.array_equal(a, b) and not np.array_equal(b, c) and not np.array_equal(a, c)


def test_randint_scheme_equals_the_index_loop():
    # the randint scheme sums arr[rng.randint(0, n, n)]; the weights give the same sums.
    n, b = 8, 25
    arr = np.arange(n * 4).reshape(n, 4) % 7
    rng = np.random.RandomState(1338)
    loop = np.stack([arr[rng.randint(0, n, n)].sum(axis=0) for _ in range(b)])
    W = note_weights(n, b, 1338, "randomstate_randint")
    assert np.array_equal(W @ arr, loop)


def test_unknown_scheme():
    with pytest.raises(ValueError):
        note_weights(3, 2, 1, "other")


def test_percentile_ci():
    x = np.arange(101, dtype=float)
    lo, hi = percentile_ci(x)
    assert (lo, hi) == (2.5, 97.5)
    y = np.concatenate([x, [np.nan, np.nan]])
    assert percentile_ci(y, drop_nan=True) == (2.5, 97.5)
    lo, hi = percentile_ci([np.nan], drop_nan=True)
    assert np.isnan(lo) and np.isnan(hi)
