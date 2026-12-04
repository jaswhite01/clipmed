"""Confusion counts and precision / recall / F1 from counts. stdlib only."""


def confusion(gold, pred):
    """(tp, fp, fn, tn) from two equal-length sequences of 0/1 or bool."""
    tp = fp = fn = tn = 0
    for g, p in zip(gold, pred):
        if p and g:
            tp += 1
        elif p:
            fp += 1
        elif g:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def prf_counts(tp, fp, fn):
    """(P, R, F1) with denominators floored at 1, so an empty case gives 0."""
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1)


def f1_counts(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def prf_nan(tp, fp, fn):
    """(P, R, F1) with F1 = 2PR / (P + R); NaN when a denominator is 0."""
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p + r else float("nan")
    return p, r, f
