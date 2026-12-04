"""masked_bce of training/masked_model.py. Needs torch and the authors bert_model."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
import torch.nn.functional as F

import paths

paths.add_authors_path()
from clipmed.training.masked_model import masked_bce  # noqa: E402


def test_equals_plain_bce_when_all_known():
    torch.manual_seed(0)
    logits, labels = torch.randn(8, 7), torch.randint(0, 2, (8, 7)).float()
    assert torch.allclose(masked_bce(logits, labels), F.binary_cross_entropy_with_logits(logits, labels))


def test_unknown_labels_are_ignored():
    torch.manual_seed(1)
    logits, labels = torch.randn(4, 7), torch.randint(0, 2, (4, 7)).float()
    labels[0, :] = -1                       # context-only row
    labels[1, 2:] = -1                      # only first two labels known
    known = labels >= 0
    expected = F.binary_cross_entropy_with_logits(logits[known], labels[known])
    assert torch.allclose(masked_bce(logits, labels), expected)
    other = logits.clone(); other[~known] += 5.0       # changing logits at unknown cells changes nothing
    assert torch.allclose(masked_bce(other, labels), expected)


def test_all_unknown_gives_zero():
    assert masked_bce(torch.randn(3, 7), -torch.ones(3, 7)).item() == 0.0
