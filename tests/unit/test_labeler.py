"""training/labeler.py: the label vector of one training row. numpy only."""
import pytest

np = pytest.importorskip("numpy")

from clipmed.common.labels import LABEL_TYPES, MARK_MEDONLY, MARK_UNLABELED, MED_INDEX, MED_LABEL
from clipmed.training.labeler import multilabel_labeler

OTHER = LABEL_TYPES[0]


def vec(x):
    out = multilabel_labeler(x)
    assert out.dtype == np.float64 and out.shape == (7,)
    return out.tolist()


def test_unlabeled_gives_seven_unknown():
    assert vec([MARK_UNLABELED]) == [-1.0] * 7


def test_medonly_with_medication_is_one_at_index_two():
    expect = [-1.0] * 7
    expect[2] = 1.0
    assert MED_INDEX == 2
    assert vec([MARK_MEDONLY, MED_LABEL]) == expect


def test_medonly_alone_is_zero_at_index_two():
    expect = [-1.0] * 7
    expect[2] = 0.0
    assert vec([MARK_MEDONLY]) == expect


def test_medonly_ignores_other_label_names():
    expect = [-1.0] * 7
    expect[2] = 0.0
    assert vec([MARK_MEDONLY, OTHER]) == expect             # the other label stays unknown, not 1


def test_plain_list_is_the_authors_multi_hot():
    assert vec([]) == [0.0] * 7
    assert vec([MED_LABEL]) == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert vec([LABEL_TYPES[6], LABEL_TYPES[0]]) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert vec([MED_LABEL, MED_LABEL]) == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("cell", [[], [MED_LABEL], [OTHER, MED_LABEL], [MARK_UNLABELED], [MARK_MEDONLY],
                                  [MARK_MEDONLY, MED_LABEL]])
def test_string_form_gives_the_same_vector(cell):
    assert vec(repr(cell)) == vec(cell)


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        multilabel_labeler(["I-Not-a-label"])


def test_unlabeled_wins_over_medonly():
    assert vec([MARK_MEDONLY, MED_LABEL, MARK_UNLABELED]) == [-1.0] * 7


def test_every_cell_train_extra_can_write_maps_to_the_intended_vector():
    """train_extra writes exactly these three cells (repr of a list)."""
    yes, no = [-1.0] * 7, [-1.0] * 7
    yes[2], no[2] = 1.0, 0.0
    assert vec(repr(["MEDONLY", "I-Medication-related followups"])) == yes
    assert vec(repr(["MEDONLY"])) == no
    assert vec(repr(["UNLABELED"])) == [-1.0] * 7


def test_other_label_order_can_be_passed():
    types = ["a", "b", "c"]
    assert multilabel_labeler(["MEDONLY", "b"], label_types=types, med_name="b").tolist() == [-1.0, 1.0, -1.0]
    assert multilabel_labeler(["c"], label_types=types, med_name="b").tolist() == [0.0, 0.0, 1.0]
