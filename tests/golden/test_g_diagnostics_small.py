"""Golden checks against saved diagnostics output. stdlib only.

regex_eval_train: neg_prec and gold/500 follow from neg_gold / neg_hits.
threshold_cost_val: P / R / F1 follow from TP / FP / FN, and the change columns agree with the band table."""
from paths import NUMBERS, read_text
from clipmed.common.metrics import prf_nan
from clipmed.common.patterns import RULE_SETS


def body(name):
    return [l for l in read_text(NUMBERS, name).splitlines() if not l.startswith("#")]


def test_regex_eval_derived_columns():
    lines = body("regex_eval_train_2026-11-13.txt")
    assert lines[0] == "rows 76576 | skipped 78 | gold Medication 1441"
    assert 76576 + 78 == 76654                                   # every training row is used or skipped
    rows = [l.replace("|", " ").split() for l in lines[2:]]
    assert [r[0] for r in rows] == list(RULE_SETS) and len(rows) == 6
    for (name, hits, prec, rec, neg_hits, neg_gold, neg_prec, per500), line in zip(rows, lines[2:]):
        hits, neg_hits, neg_gold = int(hits), int(neg_hits), int(neg_gold)
        nprec = neg_gold / neg_hits
        assert "%.3f" % nprec == neg_prec and "%.0f" % (500 * nprec) == per500
        tp = [t for t in range(hits + 1) if "%.3f" % (t / hits) == prec and "%.3f" % (t / 1441) == rec]
        assert len(tp) >= 1 and neg_gold <= max(tp) and neg_hits <= hits      # some whole number of hits gives both printed ratios
        assert line == "%-14s %7d %8s %8s | %9d %9d %10.3f %12.0f" % (name, hits, prec, rec, neg_hits, neg_gold, nprec, 500 * nprec)


def test_threshold_cost_derived_columns():
    lines = body("threshold_cost_val_2026-11-13.txt")
    assert lines[0] == "rows 15249, gold Medication 331, operating threshold 0.24 (prediction = prob > threshold)"
    bands = [l.split() for l in lines[3:7]]
    pos, neg = [int(b[2]) for b in bands], [int(b[3]) for b in bands]
    table = [l.split() for l in lines[9:13]]
    assert [t[0] for t in table] == ["0.24", "0.18", "0.12", "0.06"]
    for t, tp, fp, fn, p, r, f, dtp, _, dfp in table:
        tp, fp, fn = int(tp), int(fp), int(fn)
        assert tp + fn == 331
        assert ("%.3f" % prf_nan(tp, fp, fn)[0], "%.3f" % prf_nan(tp, fp, fn)[1], "%.3f" % prf_nan(tp, fp, fn)[2]) == (p, r, f)
        assert dtp == "+%d" % (tp - 228) and dfp == "+%d" % (fp - 99)
    # lowering the threshold to a band's lower edge adds that band's rows (the edge value itself excepted: > against >=)
    tps, fps = [int(t[1]) for t in table], [int(t[2]) for t in table]
    assert [tps[k + 1] - tps[k] for k in range(3)] == [pos[3], pos[2], pos[1]]
    assert [fps[k + 1] - fps[k] for k in range(3)] == [neg[3], neg[2], neg[1]]
    assert int(table[3][3]) == pos[0] and sum(pos) + 228 == 331                 # misses at 0.06 = positives in the lowest band
    assert sum(pos) + sum(neg) + 228 + 99 == 15249
