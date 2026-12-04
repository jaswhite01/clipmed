"""Score one split with a CLIP model and save the probabilities and predictions."""
import argparse
from datetime import datetime
from functools import partial
import json
import os
import platform
import socket
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from clipmed.common.io import sha256

LIBRARIES = ["torch", "transformers", "tokenizers", "numpy", "pandas", "gensim"]
TASK = "multilabel"


def git_commit(path):
    try:
        out = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def load_split(sentence_csv, ids_csv):
    """(ids, rows of those notes sorted by note and sentence index); stops on duplicate ids, ids without rows and duplicated (doc_id, sent_index)."""
    ids = pd.read_csv(ids_csv, header=None)[0].astype(int)  # ID lists have no header row
    assert ids.is_unique, "duplicate IDs in the split file"
    df = pd.read_csv(sentence_csv)
    df = df[df["doc_id"].isin(ids)]
    missing = set(ids) - set(df["doc_id"])
    assert not missing, f"{len(missing)} IDs not found in the sentence file"
    df = df.sort_values(["doc_id", "sent_index"], kind="stable").reset_index(drop=True)
    dup = int(df.duplicated(["doc_id", "sent_index"]).sum())
    assert dup == 0, f"{dup} duplicated (doc_id, sent_index) rows"
    return ids, df


def label_names(label_types, label2abbrev):
    """Column suffixes of the predictions file, in label order."""
    return [label2abbrev[l].lower().replace(" ", "_") for l in label_types]


def apply_thresholds(probs, thresholds):
    """0/1 per label; strict >, as in the authors' test_load.py. Equal to the threshold gives 0."""
    return [int(probs[j] > thresholds[j]) for j in range(len(probs))]


def index_stats(df):
    """(steps other than +1 within a note, notes not starting at 0), over the rows the
    authors' loader keeps (rows with a sentence)."""
    kept = df.dropna(subset=["sentence"])
    steps = kept.groupby("doc_id")["sent_index"].diff().dropna()
    n_gaps = int((steps != 1).sum())
    n_bad_start = int((kept.groupby("doc_id")["sent_index"].min() != 0).sum())
    return n_gaps, n_bad_start


def load_authors(clip_dir):
    """The authors' classes and functions as a dict (their folder goes at the end of sys.path)."""
    os.environ.setdefault("MPLBACKEND", "Agg")  # the authors code imports pyplot
    sys.path.append(os.path.join(clip_dir, "sentclf"))
    from neural_baselines import SentEvalDataset
    from bert_model import BertSequenceMultilabelClassificationContext
    from bert import ctx_collator, select_inputs
    from constants import LABEL_TYPES, label2abbrev
    return {"SentEvalDataset": SentEvalDataset, "Model": BertSequenceMultilabelClassificationContext,
            "ctx_collator": ctx_collator, "select_inputs": select_inputs,
            "LABEL_TYPES": LABEL_TYPES, "label2abbrev": label2abbrev}


def load_model(authors, model_dir, n_context):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = authors["Model"].from_pretrained(model_dir)
    model.set_sep_token_id(tokenizer.sep_token_id)
    model.set_n_context_sentences(n_context)
    model.set_task(TASK)
    return model, tokenizer


def make_loader(authors, tokenizer, n_context, fname=None, df=None):
    """(dataset, loader): one row per batch, in table order, with the authors' context collator."""
    from torch.utils.data import DataLoader
    dataset = authors["SentEvalDataset"](fname, TASK, n_context_sentences=n_context, df=df)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        collate_fn=partial(authors["ctx_collator"], task=TASK, tokenizer=tokenizer, eval=True))
    return dataset, loader


def score_split(model, loader, thresholds, names, device, select_inputs, limit=None):
    """One output row per scored input row: ids, then gold / prob / pred per label, then the model input."""
    import torch
    from tqdm import tqdm
    rows = []
    with torch.no_grad():
        for i, x in enumerate(tqdm(loader)):
            if limit is not None and i >= limit:
                break
            inputs = {k: v.to(device) for k, v in select_inputs(x).items()}
            _, logits = model(**inputs)
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
            gold = x["labels"][0].numpy()
            pred = apply_thresholds(probs, thresholds)
            row = {"doc_id": x["doc_ids"][0], "sent_index": x["sent_ixs"][0]}
            for j, name in enumerate(names):
                row[f"gold_{name}"] = int(gold[j])
                row[f"prob_{name}"] = float(probs[j])
                row[f"pred_{name}"] = pred[j]
            row["model_input"] = x["sentences"][0]  # real text: keep this file local
            rows.append(row)
    return pd.DataFrame(rows)


def build_manifest(args, label_types, n_ids, n_rows_in_split, n_missing_sentence, out, started, elapsed):
    import importlib.metadata as md
    import torch
    return {
        "args": vars(args),
        "libraries": {n: md.version(n) for n in LIBRARIES},
        "weights_sha256": sha256(os.path.join(args.model_dir, "pytorch_model.bin")),
        "thresholds_sha256": sha256(args.thresholds),
        "label_order": label_types,
        "n_ids": int(n_ids),
        "n_rows_in_split": int(n_rows_in_split),
        "n_missing_sentence": n_missing_sentence,
        "n_rows_scored": int(len(out)),
        "n_gold_medication": int(out["gold_medication"].sum()),
        "started": started,
        "elapsed_seconds": round(elapsed, 1),
        "rows_per_second": round(len(out) / elapsed, 2),
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
        "python": platform.python_version(),
        "clip_repo_commit": git_commit(args.clip_dir),
        "sentence_csv_sha256": sha256(args.sentence_csv),
        "ids_csv_sha256": sha256(args.ids_csv),
        "command": " ".join(sys.argv),
    }


def main(argv=None):
    import torch
    p = argparse.ArgumentParser(prog="clipmed predict split", description=__doc__.split("\n")[0])
    p.add_argument("--clip-dir", required=True, help="authors' repo folder")
    p.add_argument("--model-dir", required=True, help="local model folder")
    p.add_argument("--thresholds", required=True, help="matching .npy file")
    p.add_argument("--sentence-csv", required=True)
    p.add_argument("--ids-csv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--split-name", default="val")
    p.add_argument("--n-context", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=None, help="score only the first N rows")
    args = p.parse_args(argv)
    t_start = time.time()
    started = datetime.now().isoformat(timespec="seconds")

    authors = load_authors(args.clip_dir)
    label_types = authors["LABEL_TYPES"]
    names = label_names(label_types, authors["label2abbrev"])

    model, tokenizer = load_model(authors, args.model_dir, args.n_context)
    model.to(args.device).eval()

    thresholds = np.load(args.thresholds)
    assert len(thresholds) == len(label_types) == 7

    ids, df = load_split(args.sentence_csv, args.ids_csv)
    n_missing_sentence = int(df["sentence"].isna().sum())
    dataset, loader = make_loader(authors, tokenizer, args.n_context, df=df)
    n_gaps, n_bad_start = index_stats(df)
    print(f"index gaps within notes: {n_gaps} | notes not starting at 0: {n_bad_start}")
    print(f"ids: {len(ids)} | rows in split: {len(df)} | "
          f"missing sentence: {n_missing_sentence} | rows the authors' loader keeps: {len(dataset)}")

    out = score_split(model, loader, thresholds, names, args.device, authors["select_inputs"], args.limit)

    os.makedirs(args.out_dir, exist_ok=True)
    out.to_csv(os.path.join(args.out_dir, f"{args.split_name}_predictions.csv"), index=False)

    elapsed = time.time() - t_start
    manifest = build_manifest(args, label_types, len(ids), len(df), n_missing_sentence, out, started, elapsed)
    with open(os.path.join(args.out_dir, f"{args.split_name}_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"scored {len(out)} rows | gold Medication positives: {manifest['n_gold_medication']}")


def main_dummy(argv=None):
    """Print one line per row of a small sentence file: ids, model input, probabilities, predicted labels."""
    import torch
    parser = argparse.ArgumentParser(prog="clipmed predict dummy", description=main_dummy.__doc__)
    parser.add_argument("--clip-dir", required=True, help="authors' repo folder")
    parser.add_argument("--model-dir", required=True, help="local model folder")
    parser.add_argument("--thresholds", required=True, help="matching .npy file")
    parser.add_argument("--data", required=True, help="sentence CSV to score")
    parser.add_argument("--n-context", type=int, default=2)
    args = parser.parse_args(argv)

    authors = load_authors(args.clip_dir)
    label_types = authors["LABEL_TYPES"]
    model, tokenizer = load_model(authors, args.model_dir, args.n_context)
    model.eval()

    thresholds = np.load(args.thresholds)
    assert len(thresholds) == len(label_types) == 7

    dataset, loader = make_loader(authors, tokenizer, args.n_context, fname=args.data)
    with torch.no_grad():
        for x in loader:
            loss, logits = model(**authors["select_inputs"](x))
            probs = torch.sigmoid(logits).squeeze().numpy()
            predicted = [label_types[i] for i in np.where(probs > thresholds)[0]]
            print(x["doc_ids"][0], x["sent_ixs"][0], x["sentences"][0], probs.tolist(), predicted)
