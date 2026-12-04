"""Synthetic inputs for tests. Invented words only; no real note text. stdlib only."""
import csv
import os
import random

LABEL_COLS = ["imaging", "appointment", "medication", "procedure", "lab", "patient_instructions", "other"]
WORDS = ["zorb", "flim", "quax", "tavi", "mepo", "drun", "silk", "vorn", "plet", "yim"]


def sentence(rng, n=4):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def gold_table(n_notes, rows_per_note, seed, p_pos=0.3, first_doc=10):
    """[(doc_id, sent_index, [seven gold 0/1])]; note 0 has no Medication positive."""
    rng = random.Random(seed)
    rows = []
    for d in range(n_notes):
        for i in range(rows_per_note):
            gold = [int(rng.random() < p_pos) for _ in LABEL_COLS]
            if d == 0:
                gold[2] = 0
            rows.append((first_doc + 3 * d, i, gold))
    return rows


def write_predictions(path, gold_rows, seed, flip=0.25):
    """A predictions file in the format of `clipmed predict split`; predictions are the gold labels with a seeded share `flip` inverted."""
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = ["doc_id", "sent_index"]
    for name in LABEL_COLS:
        header += ["gold_" + name, "prob_" + name, "pred_" + name]
    header.append("model_input")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for doc, ix, gold in gold_rows:
            row = [doc, ix]
            for g in gold:
                pred = g if rng.random() >= flip else 1 - g
                prob = round(0.5 + 0.4 * rng.random(), 6) if pred else round(0.2 * rng.random(), 6)
                row += [g, prob, pred]
            row.append(" [SEP] ".join(sentence(rng) for _ in range(5)))
            w.writerow(row)


LABEL_TYPES = ["I-Imaging-related followup", "I-Appointment-related followup", "I-Medication-related followups",
               "I-Procedure-related followup", "I-Lab-related followup",
               "I-Case-specific instructions for patient", "I-Other helpful contextual information"]
ATTRS = ["Imaging", "Appointment", "Medication", "Procedure", "Lab", "Patient_Instructions", "Other"]

# Column names of the hand-made ETUDE table; the recount reads only ClassType, Class, TP, FP, FN and F1, the rest are placeholders.
ETUDE_HEADER = ["MatchType", "ClassType", "Class", "SubClass", "Context", "TP", "FP", "TN", "FN",
                "Precision", "Recall", "F1"]


def write_input_csv(path, gold_rows, seed=5):
    """The small input file of the smoke test: doc_id, sent_index, sentence, labels."""
    rng = random.Random(seed)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "sent_index", "sentence", "labels"])
        for doc, ix, gold in gold_rows:
            w.writerow([doc, ix, sentence(rng), repr([t for t, g in zip(LABEL_TYPES, gold) if g])])


def read_counts(pred_path, doc_ids=None):
    """{column suffix: (tp, fp, fn)} straight from a predictions file (stdlib)."""
    out = {name: [0, 0, 0] for name in LABEL_COLS}
    with open(pred_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if doc_ids is not None and int(r["doc_id"]) not in doc_ids:
                continue
            for name in LABEL_COLS:
                g, p = int(r["gold_" + name]), int(r["pred_" + name])
                out[name][0] += g and p
                out[name][1] += (not g) and p
                out[name][2] += g and (not p)
    return {k: tuple(v) for k, v in out.items()}


def write_etude_tsv(path, counts, omit=(), change=None):
    """An ETUDE-style table from {column suffix: (tp, fp, fn)}: one Pivot row per label plus one
    row of another type. F1 is left empty when undefined. `omit` drops labels; `change` adds to TP."""
    change = change or {}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(ETUDE_HEADER)
        w.writerow(["exact", "Total", "micro-average", "", "", 1, 1, 1, 1, 0.5, 0.5, 0.5])
        for name, attr in zip(LABEL_COLS, ATTRS):
            if name in omit:
                continue
            tp, fp, fn = counts[name]
            tp += change.get(name, 0)
            p = tp / (tp + fp) if tp + fp else ""
            r = tp / (tp + fn) if tp + fn else ""
            f1 = 2 * p * r / (p + r) if p != "" and r != "" and p + r else ""
            w.writerow(["exact", "Pivot", attr, "", "", float(tp), float(fp), 0.0, float(fn), p, r, f1])


def write_results_dir(root, folders, n_notes=6, rows_per_note=5, gold_seed=7, split="test"):
    """One folder per model under root, each with <split>_predictions.csv; same gold everywhere."""
    gold_rows = gold_table(n_notes, rows_per_note, gold_seed)
    for k, folder in enumerate(folders):
        write_predictions(os.path.join(root, folder, split + "_predictions.csv"), gold_rows, seed=100 + k)
    return gold_rows


# tiny random BERT for tests that need a model folder (no real weights)

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<", ">", "_", "doc", "start", "end",
         "##_", "##start", "##end", "##doc"] + WORDS


def tiny_bert_base(path):
    """A base-model folder: config.json (2 layers, hidden 16) and vocab.txt with the invented words."""
    from transformers import BertConfig
    os.makedirs(path, exist_ok=True)
    BertConfig(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
               intermediate_size=32, max_position_embeddings=512).save_pretrained(path)
    with open(os.path.join(path, "vocab.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(VOCAB) + "\n")
    return path


def tiny_model(base, seed):
    """The authors context model with seeded random weights (paths.add_authors_path() first)."""
    import torch
    from transformers import BertConfig
    from bert_model import BertSequenceMultilabelClassificationContext
    torch.manual_seed(seed)
    return BertSequenceMultilabelClassificationContext(BertConfig.from_pretrained(base, num_labels=7))


def tiny_checkpoint(base, path, seed):
    """A .pth state dict as the training script saves it."""
    import torch
    import paths
    paths.add_authors_path()
    torch.save(tiny_model(base, seed).state_dict(), path)
    return path


def tiny_model_dir(path, seed=3):
    """A model folder that from_pretrained and AutoTokenizer can load (config, weights, vocab)."""
    import paths
    paths.add_authors_path()
    tiny_bert_base(path)
    tiny_model(path, seed).save_pretrained(path)
    return path


def write_sentence_csv(path, gold_rows, seed=5, blank_rows=()):
    """A sentence file in the CLIP format: doc_id, sent_index, sentence (token list as text), labels.
    Rows whose position is in blank_rows get an empty sentence cell."""
    rng = random.Random(seed)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "sent_index", "sentence", "labels"])
        for k, (doc, ix, gold) in enumerate(gold_rows):
            toks = "" if k in blank_rows else repr(sentence(rng, 3 + k % 3).split())
            w.writerow([doc, ix, toks, repr([t for t, g in zip(LABEL_TYPES, gold) if g])])
