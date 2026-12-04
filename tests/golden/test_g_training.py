"""Guards for scripts/make_train_scripts.py (the training scripts are the authors' bert.py plus its edits) and masked_model.py.

The tests that build the scripts need the authors' sentclf/bert.py (external/clip, or CLIPMED_CLIP_DIR).
"""
import difflib
import hashlib
import os
import subprocess
import sys

import pytest

from paths import BERT, CLIP, MAKE_TRAIN, TRAINING, read_text, require

SOURCE = "asappresearch/clip"
COMMIT = "405cad94de099739822aaf2170105fc0dd569234"

SELECT_OLD = "def select_inputs(x):"
SELECT_NEW = "def select_inputs(x, args=None):"
PATH_OLD = "        args.model = 'emilyalsentzer/Bio_Discharge_Summary_BERT'"
# the base-model folder comes from an option or the environment
PATH_NEW = [
    '    parser.add_argument("--base_model_dir", type=str, default=os.environ.get("CLIP_BASE_MODEL_DIR"), '
    'help="folder of the base model for clinicalbert_disch (default: environment variable CLIP_BASE_MODEL_DIR)")',
    "        if not args.base_model_dir:",
    '            parser.error("clinicalbert_disch needs --base_model_dir or the environment variable CLIP_BASE_MODEL_DIR")',
    "        args.model = args.base_model_dir",
]
EVAL_OLD = "            evaluate_during_training=True,"
OPT_OLD = "    optimizer, scheduler = trainer.get_optimizers(t_total)"
OPT_NEW = ["#     optimizer, scheduler = trainer.get_optimizers(t_total)",
           "    trainer.create_optimizer_and_scheduler(num_training_steps=t_total)",
           "    optimizer, scheduler = trainer.optimizer, trainer.lr_scheduler"]
MAKEDIRS = "    os.makedirs(out_dir, exist_ok=True)"
LABELER_IMPORT = "from clipmed.training.labeler import multilabel_labeler"
LABELER_BLOCK = [
    "def multilabel_labeler(label):",
    "    # convert list of label names to a multi-hot array",
    "    if isinstance(label, str):",
    "        label = eval(label)",
    "    label_ixs = [LABEL_TYPES.index(l) for l in label]",
    "    label = np.zeros(len(LABEL_TYPES))",
    "    label[label_ixs] = 1",
    "    return label",
]


def changed(a, b):
    """(lines only in a, lines only in b), in file order."""
    removed, added = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            removed += a[i1:i2]
            added += b[j1:j2]
    return removed, added


def patched(name, tmp_path):
    """Lines of scripts/make_train_scripts.py's <name>.py, built in tmp_path (nothing in external/ is changed)."""
    require(BERT, "authors' code (external/clip) not found; set CLIPMED_CLIP_DIR")
    out = tmp_path / "work"
    if not (out / (name + ".py")).exists():
        res = subprocess.run([sys.executable, MAKE_TRAIN, str(out)], env=dict(os.environ, CLIP_DIR=CLIP),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert res.returncode == 0, res.stderr
    return (out / (name + ".py")).read_text(encoding="utf-8").splitlines()


def changes(name, tmp_path):
    """(removed lines, added lines) going from the authors' bert.py to <name>.py, in file order."""
    new = patched(name, tmp_path)                     # skips first if bert.py is missing
    return changed(read_text(BERT).splitlines(), new)


def test_masked_model_is_the_file_the_models_were_trained_with():
    with open(os.path.join(TRAINING, "masked_model.py"), "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    assert md5 == "7e88cfb760607e8fe7765cb4f9aeaf7d"


def test_script_names_the_source():
    head = read_text(MAKE_TRAIN).split('"""')[1]
    assert SOURCE in head and "sentclf/bert.py" in head and COMMIT in head


def test_control_script_changes_exactly_these_lines(tmp_path):
    removed, added = changes("train_control", tmp_path)
    assert removed == [SELECT_OLD, PATH_OLD, EVAL_OLD, OPT_OLD]
    assert added == [SELECT_NEW] + PATH_NEW + [MAKEDIRS] + OPT_NEW


def test_treat_script_changes_exactly_these_lines(tmp_path):
    removed, added = changes("train_treat", tmp_path)
    assert removed == (LABELER_BLOCK + [SELECT_OLD, "        return BertSequenceMultilabelClassificationContext",
                                        PATH_OLD, EVAL_OLD, OPT_OLD])
    assert added == (["from masked_model import MaskedContextModel", LABELER_IMPORT, SELECT_NEW,
                      "        return MaskedContextModel"] + PATH_NEW + [MAKEDIRS] + OPT_NEW)


def test_control_and_treatment_differ_by_the_masked_import_the_labeler_and_the_model_class(tmp_path):
    removed, added = changed(patched("train_control", tmp_path), patched("train_treat", tmp_path))
    assert added == ["from masked_model import MaskedContextModel",        # the masked model is imported
                     LABELER_IMPORT,                                       # the labeler handles the markers
                     "        return MaskedContextModel"]                  # the model class
    assert removed[0] == "def multilabel_labeler(label):" and len(removed) == 9
    assert removed[-1] == "        return BertSequenceMultilabelClassificationContext"


def test_no_home_path_left_in_training():
    for name in os.listdir(TRAINING):
        if name.endswith(".py"):
            assert "/home/" not in read_text(TRAINING, name), name


# how the training scripts use test.csv

def indent(line):
    return len(line) - len(line.lstrip())


def run_test_block(src):
    """Line numbers (0-based) of the body of the last `if args.run_test:` in main()."""
    starts = [i for i, l in enumerate(src) if l.strip() == "if args.run_test:"]
    assert len(starts) == 1
    body, i = [], starts[0] + 1
    while i < len(src) and (not src[i].strip() or indent(src[i]) > indent(src[starts[0]])):
        body.append(i)
        i += 1
    return starts[0], body


@pytest.mark.parametrize("name", ["train_control", "train_treat"])
def test_test_file_is_loaded_but_used_only_under_run_test(name, tmp_path):
    src = patched(name, tmp_path)
    head, body = run_test_block(src)

    # the name is derived from the training file name, once
    fname = [i for i, l in enumerate(src) if "test_fname" in l]
    assert src[fname[0]].strip() == "test_fname = args.train_fname.replace('train', 'test')"
    # ... and read into a dataset in both branches, with no condition on run_test
    built = [i for i in fname[1:]]
    assert [src[i].strip().split("(")[0] for i in built] == ["test_dataset = SentDataset", "test_dataset = SentEvalDataset"]
    assert all(i < head for i in built)

    # every other use of the dataset is inside `if args.run_test:`
    uses = [i for i, l in enumerate(src) if "test_dataset" in l and i not in built]
    assert len(uses) == 1 and uses[0] in body
    assert src[uses[0]].strip().startswith("te_loader = DataLoader(test_dataset,")
    assert all(i in body for i, l in enumerate(src) if "te_loader" in l)

    # the block comes after the thresholds are saved, and the Trainer never sees the test set
    saved = [i for i, l in enumerate(src) if "np.save(f'{out_dir}/label_threshs.npy'" in l and not l.strip().startswith("#")]
    assert len(saved) == 1 and saved[0] < head
    assert [l.strip() for l in src if "do_predict" in l] == ["do_predict=args.run_test,"]
    trainer = src.index("    trainer = Trainer(")
    assert not any("test" in l for l in src[trainer:trainer + 7])
