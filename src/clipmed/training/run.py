"""Runs a training script made by scripts/make_train_scripts.py, from --train-dir or CLIPMED_TRAIN_DIR.

The scripts import the authors' modules by bare name, so sentclf/ must be on PYTHONPATH."""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

NO_DIR = """no training script folder given. Make the scripts and name the folder:
  python scripts/make_train_scripts.py <work dir>
  export CLIPMED_TRAIN_DIR=<work dir>        (or pass --train-dir <work dir>)"""


def _train_dir(argv):
    """(folder, argv without --train-dir <folder>); folder is None when neither source names one."""
    argv = list(argv)
    if "--train-dir" in argv:
        i = argv.index("--train-dir")
        if i + 1 < len(argv):
            folder = argv[i + 1]
            del argv[i:i + 2]
            return folder, argv
    return os.environ.get("CLIPMED_TRAIN_DIR"), argv


def _run(script, argv):
    folder, argv = _train_dir(argv)
    path = os.path.join(os.path.expanduser(folder), script) if folder else None
    if not path or not os.path.isfile(path):
        print(NO_DIR if not path else "not found: %s\n%s" % (path, NO_DIR), file=sys.stderr)
        return 2
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    sys.argv = [path] + argv
    runpy.run_path(path, run_name="__main__")


def main_control(argv):
    return _run("train_control.py", argv)


def main_treat(argv):
    return _run("train_treat.py", argv)
