"""Turn a training checkpoint (.pth state dict) into a model folder that from_pretrained can load."""
import os
import shutil
import sys


def convert(base, ckpt, out, clip_dir):
    """Load ckpt into the authors' model (config and vocab.txt from base; class from clip_dir/sentclf) and save it to out."""
    import torch
    sys.path.insert(0, os.path.join(clip_dir, "sentclf"))
    from transformers import BertConfig
    from bert_model import BertSequenceMultilabelClassificationContext
    cfg = BertConfig.from_pretrained(base, num_labels=7)
    model = BertSequenceMultilabelClassificationContext(cfg)
    print(model.load_state_dict(torch.load(ckpt, map_location="cpu")))   # expect: all keys matched
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    shutil.copy(os.path.join(base, "vocab.txt"), out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 4:
        print("usage: clipmed training convert <base_model_dir> <checkpoint.pth> <out_dir> <clip_dir>", file=sys.stderr)
        return 2
    base, ckpt, out, clip_dir = argv[0:4]
    convert(base, ckpt, out, clip_dir)
