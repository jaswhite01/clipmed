import os
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import sys
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--clip-dir", required=True, help="authors' repo folder")
parser.add_argument("--model-dir", required=True, help="local model folder")
parser.add_argument("--thresholds", required=True, help="matching .npy file")
parser.add_argument("--data", required=True, help="sentence CSV to score")
parser.add_argument("--n-context", type=int, default=2)
args = parser.parse_args()

sys.path.append(os.path.join(args.clip_dir, "sentclf"))
from neural_baselines import SentEvalDataset
from bert_model import BertSequenceMultilabelClassificationContext
from bert import ctx_collator, select_inputs
from constants import LABEL_TYPES

TASK = "multilabel"

model = BertSequenceMultilabelClassificationContext.from_pretrained(args.model_dir)
tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
model.set_sep_token_id(tokenizer.sep_token_id)
model.set_n_context_sentences(args.n_context)
model.set_task(TASK)
model.eval()

thresholds = np.load(args.thresholds)
assert len(thresholds) == len(LABEL_TYPES) == 7

dataset = SentEvalDataset(args.data, TASK, n_context_sentences=args.n_context)
loader = DataLoader(dataset, batch_size=1, shuffle=False,
                    collate_fn=partial(ctx_collator, task=TASK, tokenizer=tokenizer, eval=True))

with torch.no_grad():
    for x in loader:
        loss, logits = model(**select_inputs(x))
        probs = torch.sigmoid(logits).squeeze().numpy()
        predicted = [LABEL_TYPES[i] for i in np.where(probs > thresholds)[0]]
        print(x["doc_ids"][0], x["sent_ixs"][0], x["sentences"][0], probs.tolist(), predicted)
