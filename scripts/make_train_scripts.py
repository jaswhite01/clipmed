"""Make train_control.py and train_treat.py in <work dir> from sentclf/bert.py of asappresearch/clip
at commit 405cad94de099739822aaf2170105fc0dd569234 (external/ is unchanged).

    python scripts/make_train_scripts.py <work dir>     then   export CLIPMED_TRAIN_DIR=<work dir>
Each edit is a find-and-replace pair that must match bert.py exactly once.
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BERT = os.path.join(os.environ.get("CLIP_DIR", os.path.join(HERE, "external", "clip")), "sentclf", "bert.py")

# Compatibility edits, shared by both arms: newer transformers, a local base model, and a results folder that exists.
CONTROL = [
    ("def select_inputs(x):\n", "def select_inputs(x, args=None):\n"),
    ('    parser.add_argument("--bert_oov_file", type=str, help="path to file of BERT OOV\'s to use for bert tokenizer")\n',
     '    parser.add_argument("--bert_oov_file", type=str, help="path to file of BERT OOV\'s to use for bert tokenizer")\n'
     '    parser.add_argument("--base_model_dir", type=str, default=os.environ.get("CLIP_BASE_MODEL_DIR"), help="folder of the base model for clinicalbert_disch (default: environment variable CLIP_BASE_MODEL_DIR)")\n'),
    ("        args.model = 'emilyalsentzer/Bio_Discharge_Summary_BERT'\n",
     "        if not args.base_model_dir:\n"
     '            parser.error("clinicalbert_disch needs --base_model_dir or the environment variable CLIP_BASE_MODEL_DIR")\n'
     "        args.model = args.base_model_dir\n"),
    ('    print(f"will put results in {out_dir}")\n',
     '    print(f"will put results in {out_dir}")\n    os.makedirs(out_dir, exist_ok=True)\n'),
    ("            evaluate_during_training=True,\n", ""),
    ("    optimizer, scheduler = trainer.get_optimizers(t_total)\n",
     "#     optimizer, scheduler = trainer.get_optimizers(t_total)\n"
     "    trainer.create_optimizer_and_scheduler(num_training_steps=t_total)\n"
     "    optimizer, scheduler = trainer.optimizer, trainer.lr_scheduler\n"),
]

# Masked-loss hooks, treatment arm only: the masked model and a labeler that understands MEDONLY / UNLABELED rows.
TREAT = CONTROL + [
    ("import matplotlib.pyplot as plt\n", "import matplotlib.pyplot as plt\nfrom masked_model import MaskedContextModel\n"),
    ("def multilabel_labeler(label):\n"
     "    # convert list of label names to a multi-hot array\n"
     "    if isinstance(label, str):\n"
     "        label = eval(label)\n"
     "    label_ixs = [LABEL_TYPES.index(l) for l in label]\n"
     "    label = np.zeros(len(LABEL_TYPES))\n"
     "    label[label_ixs] = 1\n"
     "    return label\n",
     "from clipmed.training.labeler import multilabel_labeler\n"),
    ("        return BertSequenceMultilabelClassificationContext\n", "        return MaskedContextModel\n"),
]


def build(text, edits):
    for old, new in edits:
        assert text.count(old) == 1, "expected exactly one match in bert.py for: %r" % old[:70]
        text = text.replace(old, new)
    return text


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/make_train_scripts.py <work dir>")
    work = sys.argv[1]
    with open(BERT, newline="") as f:
        source = f.read()
    os.makedirs(work, exist_ok=True)
    for arm, edits in (("control", CONTROL), ("treat", TREAT)):
        with open(os.path.join(work, "train_%s.py" % arm), "w", newline="") as f:
            f.write(build(source, edits))
    print("wrote %s/train_control.py and %s/train_treat.py" % (work, work))


if __name__ == "__main__":
    main()
