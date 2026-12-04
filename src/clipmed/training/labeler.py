"""The label vector of one training row. numpy only.

Derived from multilabel_labeler in sentclf/bert.py:35-42 of asappresearch/clip
(commit 405cad94de099739822aaf2170105fc0dd569234). UNLABELED and MEDONLY are added:
  UNLABELED  every label unknown (-1): a context-only row, adds nothing to the loss
  MEDONLY    only Medication is known (1 if Medication is listed, else 0); the rest -1
"""
import numpy as np

from clipmed.common.labels import LABEL_TYPES, MARK_MEDONLY, MARK_UNLABELED, MED_LABEL


def multilabel_labeler(label, label_types=LABEL_TYPES, med_name=MED_LABEL):
    if isinstance(label, str):
        label = eval(label)
    if MARK_UNLABELED in label:
        return -np.ones(len(label_types))
    if MARK_MEDONLY in label:
        out = -np.ones(len(label_types))
        out[label_types.index(med_name)] = 1.0 if med_name in label else 0.0
        return out
    label_ixs = [label_types.index(l) for l in label]
    label = np.zeros(len(label_types))
    label[label_ixs] = 1
    return label
