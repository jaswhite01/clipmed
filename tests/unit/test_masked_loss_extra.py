"""Extra tests for masked_bce. Needs torch and the authors bert_model."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
import torch.nn.functional as F

import paths

paths.add_authors_path()
from clipmed.training.masked_model import masked_bce  # noqa: E402


def test_equals_plain_bce_when_all_known():
    torch.manual_seed(0)
    z = torch.randn(8, 7)
    y = (torch.rand(8, 7) > 0.7).float()
    assert torch.allclose(masked_bce(z, y), F.binary_cross_entropy_with_logits(z, y))


def test_excluded_known_label_is_ignored():
    torch.manual_seed(1)
    z = torch.randn(4, 7, requires_grad=True)
    y = (torch.rand(4, 7) > 0.5).float()
    y2 = y.clone()
    y2[1, 3] = -1                                        # a label that was known, now unknown
    keep = torch.ones_like(y, dtype=torch.bool)
    keep[1, 3] = False
    expect = F.binary_cross_entropy_with_logits(z[keep], y[keep])   # mean over the other 27 entries
    got = masked_bce(z, y2)
    assert torch.allclose(got, expect)
    got.backward()
    assert z.grad[1, 3].item() == 0.0                    # no gradient into the excluded entry
    assert y2[1, 3].item() == -1                         # the label tensor was not changed


def test_all_unknown_is_zero_and_finite():
    z = torch.randn(3, 7, requires_grad=True)
    y = -torch.ones(3, 7)
    loss = masked_bce(z, y)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.isfinite(z.grad).all()
    assert (z.grad == 0).all()


def test_extreme_logits_stay_finite():
    z = torch.tensor([[1e4, -1e4, 0.0]], requires_grad=True)
    y = torch.tensor([[-1.0, 1.0, 0.0]])
    loss = masked_bce(z, y)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(z.grad).all()
