"""Note-level bootstrap weights and percentile intervals. Needs numpy."""
import numpy as np

SCHEMES = ("generator_multinomial", "randomstate_multinomial", "randomstate_randint")


def note_weights(n_notes, n_boot, seed, scheme):
    """(n_boot, n_notes) draw counts per resample. The schemes use different RNG calls, so one seed gives different draws."""
    if scheme == "generator_multinomial":
        rng = np.random.default_rng(seed)
        return rng.multinomial(n_notes, np.full(n_notes, 1.0 / n_notes), size=n_boot)
    if scheme == "randomstate_multinomial":
        rng = np.random.RandomState(seed)
        return rng.multinomial(n_notes, [1.0 / n_notes] * n_notes, size=n_boot).astype(float)
    if scheme == "randomstate_randint":
        rng = np.random.RandomState(seed)
        return np.stack([np.bincount(rng.randint(0, n_notes, n_notes), minlength=n_notes)
                         for _ in range(n_boot)])
    raise ValueError("unknown scheme %r; use one of %s" % (scheme, SCHEMES))


def percentile_ci(x, drop_nan=False):
    """95% percentile interval (2.5, 97.5); drop_nan removes NaNs first, (nan, nan) if none are left."""
    if not drop_nan:
        return np.percentile(x, [2.5, 97.5])
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)
