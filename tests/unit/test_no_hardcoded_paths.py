"""No hard-coded home or cluster path in the package or its scripts. stdlib only.

Reads every file under src and scripts as text. Compiled files
(__pycache__, *.pyc) are not source and are not read.
"""
import os

import pytest

from paths import ROOT, SRC

SCRIPTS = os.path.join(ROOT, "scripts")
FORBIDDEN = ["/home/", "/Users/", "/scratch"]      # home folders, cluster scratch


def source_files(root):
    out = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        out += [os.path.join(folder, f) for f in sorted(files) if not f.endswith((".pyc", ".pyo"))]
    return out


def hits(path, needles=FORBIDDEN):
    with open(path, encoding="utf-8") as f:
        return ["%s:%d: %s" % (os.path.relpath(path, ROOT), n, needle)
                for n, line in enumerate(f, start=1) for needle in needles if needle in line]


def test_the_scan_sees_the_package():
    files = source_files(SRC)
    names = {os.path.relpath(p, SRC).replace(os.sep, "/") for p in files}
    assert {"clipmed/cli.py", "clipmed/training/run.py", "clipmed/training/labeler.py",
            "clipmed/prediction/predict.py"} <= names
    assert len(files) >= 30 and not any("__pycache__" in p for p in files)


@pytest.mark.parametrize("root", [SRC, SCRIPTS], ids=["src", "scripts"])
def test_no_hardcoded_path(root):
    found = [h for p in source_files(root) for h in hits(p)]
    assert found == []


def test_the_scan_finds_a_planted_path(tmp_path):
    p = tmp_path / "planted.py"
    p.write_text("x = 1\nMODEL = '/home/someone/models/m'\n", encoding="utf-8")
    assert [h.rsplit(":", 2)[1:] for h in hits(str(p))] == [["2", " /home/"]]
    assert source_files(str(tmp_path)) == [str(p)]
