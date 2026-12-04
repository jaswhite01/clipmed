"""Golden check for labeling/calib.py: the line in numbers/calibration_note.txt follows from the counts recorded there. stdlib only."""
import re

from paths import NUMBERS, read_text
from clipmed.labeling import calib


def test_calibration_numbers_from_the_recorded_counts():
    note = read_text(NUMBERS, "calibration_note.txt")
    m = re.search(r"TP (\d+), FP (\d+), FN (\d+), TN (\d+)\. Agreement (\d\.\d+), Cohen's kappa (\d\.\d+)", note)
    tp, fp, fn, tn = (int(x) for x in m.groups()[:4])
    assert (tp, fp, fn, tn) == (20, 6, 5, 17)
    line = "agreement %.3f | kappa %.3f | precision %.3f | recall %.3f" % calib.agreement(tp, fp, fn, tn)
    assert line == "agreement 0.771 | kappa 0.540 | precision 0.769 | recall 0.800"
    assert ("%.3f" % calib.agreement(tp, fp, fn, tn)[0], "%.3f" % calib.agreement(tp, fp, fn, tn)[1]) == m.groups()[4:]
    counts = re.search(r"(\d+) rows left blank, (\d+) marked unsure, (\d+) scored", note)
    assert [int(x) for x in counts.groups()] == [2, 10, tp + fp + fn + tn] and 2 + 10 + 48 == 60
