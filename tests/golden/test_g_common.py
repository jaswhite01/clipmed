"""Golden check of clipmed.common.labels against the authors' constants.py (read as text, never imported). stdlib only."""
import ast

from paths import CLIP, read_text
from clipmed.common import labels


def test_label_order_is_the_authors():
    tree = ast.parse(read_text(CLIP, "sentclf", "constants.py"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("LABEL_TYPES", "label2abbrev"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    assert labels.LABEL_TYPES == found["LABEL_TYPES"]
    assert labels.LABEL2ABBREV == found["label2abbrev"]
    assert list(labels.LABEL2ABBREV) == list(found["label2abbrev"])
