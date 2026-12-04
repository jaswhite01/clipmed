import torch.nn.functional as F
from bert_model import BertSequenceMultilabelClassificationContext   # authors' class, via PYTHONPATH


def masked_bce(logits, labels):
    """BCE over known labels only; labels < 0 mean 'unknown'. Equals the authors' plain mean BCE when nothing is unknown."""
    mask = (labels >= 0).float()
    per = F.binary_cross_entropy_with_logits(logits, labels.clamp(min=0), reduction="none")
    return (per * mask).sum() / mask.sum().clamp(min=1.0)


class MaskedContextModel(BertSequenceMultilabelClassificationContext):
    """Same parameters as the authors' model (checkpoints interchangeable); only the loss differs."""
    def forward(self, *args, labels=None, **kwargs):
        outputs = super().forward(*args, labels=None, **kwargs)
        if labels is None:
            return outputs
        return (masked_bce(outputs[0], labels),) + outputs
