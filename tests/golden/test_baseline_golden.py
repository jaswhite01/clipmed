"""The released model on the authors dummy file: 7 rows of numbers/golden_dnote_dummy.txt within 1e-5.
Needs the released model folder: CLIP_MODEL_DIR=<folder> pytest tests/golden/test_baseline_golden.py"""
import ast
import os
import re

import pytest

np = pytest.importorskip("numpy")

from paths import CLIP, NUMBERS, require, run_new

GOLDEN = os.path.join(NUMBERS, "golden_dnote_dummy.txt")
LINE = re.compile(r"^(\d+) (\d+) .*?(\[[-0-9eE.,+ ]+\]) (\[.*\])$")


def parse(text):
    rows = []
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if m:
            rows.append((int(m.group(1)), int(m.group(2)),
                         np.array(ast.literal_eval(m.group(3))), ast.literal_eval(m.group(4))))
    return rows


@pytest.mark.skipif(not os.environ.get("CLIP_MODEL_DIR"), reason="set CLIP_MODEL_DIR to the released model folder")
def test_dummy_matches_golden():
    require(os.path.join(CLIP, "dummy_test_data.csv"), "authors' code (external/clip) not found; set CLIPMED_CLIP_DIR")
    res = run_new("predict", "dummy", "--clip-dir", CLIP, "--model-dir", os.environ["CLIP_MODEL_DIR"],
                  "--thresholds", os.path.join(CLIP, "clip_dnote_label_threshs.npy"),
                  "--data", os.path.join(CLIP, "dummy_test_data.csv"), env_extra={"MPLBACKEND": "Agg"})
    assert res.returncode == 0, res.stderr.decode()[-2000:]
    new, old = parse(res.stdout.decode()), parse(open(GOLDEN).read())
    assert len(old) == 7 and len(new) == len(old)
    for (d1, s1, p1, l1), (d2, s2, p2, l2) in zip(new, old):
        assert (d1, s1) == (d2, s2) and l1 == l2          # same rows, same predicted labels
        assert np.allclose(p1, p2, atol=1e-5)


def test_saved_golden_file_parses_to_seven_rows():
    rows = parse(open(GOLDEN).read())
    assert len(rows) == 7 and all(len(p) == 7 for _, _, p, _ in rows)
