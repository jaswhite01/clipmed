"""Folders of the repository, relative to this file. The CLIP authors' code is the submodule external/clip;
tests that read it skip when it is missing. CLIPMED_CLIP_DIR points at another checkout (the folder holding sentclf/)."""
import os
import subprocess
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)                      # the repository root
SRC = os.path.join(ROOT, "src")
NUMBERS = os.path.join(ROOT, "numbers")
MAKE_TRAIN = os.path.join(ROOT, "scripts", "make_train_scripts.py")   # builds train_control.py / train_treat.py
EXTERNAL = os.path.join(ROOT, "external")
CLIP = os.path.expanduser(os.environ.get("CLIPMED_CLIP_DIR") or os.path.join(EXTERNAL, "clip"))
AUTHORS = os.path.join(CLIP, "sentclf")            # the authors' modules (imported by bare name)
BERT = os.path.join(AUTHORS, "bert.py")
TRAINING = os.path.join(SRC, "clipmed", "training")


def require(path, reason):
    """Skip the calling test (or the whole module, when called at import) if path is missing."""
    if not os.path.exists(path):
        pytest.skip(reason, allow_module_level=True)


def add_authors_path():
    """Put the authors' sentclf/ on sys.path; skips when it is missing. Call pytest.importorskip("torch") first."""
    require(AUTHORS, "authors' code (external/clip/sentclf) not found; set CLIPMED_CLIP_DIR")
    os.environ.setdefault("MPLBACKEND", "Agg")   # the authors' code imports pyplot
    if AUTHORS not in sys.path:
        sys.path.insert(0, AUTHORS)


def read_text(*parts):
    path = os.path.join(*parts)
    if parts[0] == CLIP:
        require(path, "authors' code (external/clip) not found; set CLIPMED_CLIP_DIR")
    with open(path, encoding="utf-8") as f:
        return f.read()


def run_new(*args, cwd=None, authors=False, env_extra=None):
    """Run `python -m clipmed <args>` with the current interpreter; authors=True adds the authors' sentclf/ to PYTHONPATH."""
    env = dict(os.environ)
    env.update(env_extra or {})
    env["PYTHONPATH"] = os.pathsep.join([SRC] + ([AUTHORS] if authors else []) + [env.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, "-m", "clipmed"] + [str(a) for a in args],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, env=env)
