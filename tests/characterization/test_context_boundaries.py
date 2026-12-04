"""Characterization of the authors' context loader (neural_baselines.py:219-235) at note boundaries. Needs torch.

Context is taken by table position, so it can cross notes; sheet.context() looks up by (doc, index) instead.
Synthetic one-word sentences name their own row: "n<doc>s<index>"."""
import pytest

pytest.importorskip("torch")
pd = pytest.importorskip("pandas")

import paths

paths.add_authors_path()
from neural_baselines import SentEvalDataset  # noqa: E402

S, E = "<DOC_START>", "<DOC_END>"


def table(keys, blank=()):
    """keys: [(doc_id, sent_index)] in table order."""
    return pd.DataFrame({"doc_id": [d for d, _ in keys], "sent_index": [i for _, i in keys],
                         "sentence": [None if k in blank else repr(["n%ds%d" % k]) for k in keys],
                         "labels": ["[]"] * len(keys)})


def contexts(keys, pos, blank=()):
    ds = SentEvalDataset(None, "multilabel", n_context_sentences=2, df=table(keys, blank))
    sent, sent_ix, annotator, labels, doc_id, ctx = ds[pos]
    assert len(ctx) == 4                                  # offsets -2, -1, +1, +2
    return list(ctx)


NOTE = [(7, i) for i in range(5)]


def test_first_and_second_row_of_a_note():
    assert contexts(NOTE, 0) == [S, S, "n7s1", "n7s2"]
    assert contexts(NOTE, 1) == [S, "n7s0", "n7s2", "n7s3"]


def test_last_and_second_to_last_row_of_the_table():
    assert contexts(NOTE, 3) == ["n7s1", "n7s2", "n7s4", E]
    assert contexts(NOTE, 4) == ["n7s2", "n7s3", E, E]


def test_last_rows_of_a_note_followed_by_a_note_that_starts_at_zero():
    keys = NOTE + [(8, 0), (8, 1), (8, 2)]
    assert contexts(keys, 3) == ["n7s1", "n7s2", "n7s4", E]     # position 5 holds index 0, not 5
    assert contexts(keys, 4) == ["n7s2", "n7s3", E, E]
    assert contexts(keys, 5) == [S, S, "n8s1", "n8s2"]          # the next note starts clean


def test_one_row_note():
    assert contexts([(7, 0)], 0) == [S, S, E, E]


def test_gap_in_sent_index_gives_doc_end_on_both_sides():
    keys = [(7, 0), (7, 1), (7, 3), (7, 4)]                      # index 2 is missing
    assert contexts(keys, 1) == [S, "n7s0", E, E]                # right side: positions hold 3 and 4, not 2 and 3
    # left side of the row after the gap: <DOC_END>, although rows 0 and 1 of the same note exist
    assert contexts(keys, 2) == [E, E, "n7s4", E]
    assert contexts(keys, 3) == [E, "n7s3", E, E]


def test_a_row_without_a_sentence_is_dropped_and_leaves_a_gap():
    """SentDataset.__init__ drops rows with an empty sentence and renumbers the table positions."""
    assert contexts(NOTE, 2, blank=((7, 2),)) == [E, E, "n7s4", E]   # position 2 is now index 3
    assert contexts(NOTE, 1, blank=((7, 2),)) == [S, "n7s0", E, E]


def test_neighbor_is_taken_across_a_note_boundary_when_the_index_continues():
    """Note 8 follows note 7 in the table and its first index continues the count."""
    keys = [(7, 0), (7, 1), (8, 2), (8, 3)]
    assert contexts(keys, 1) == [S, "n7s0", "n8s2", "n8s3"]      # right context comes from note 8
    assert contexts(keys, 2) == ["n7s0", "n7s1", "n8s3", E]      # left context comes from note 7
    # with the usual numbering (every note starts at 0) this cannot happen
    keys = [(7, 0), (7, 1), (8, 0), (8, 1)]
    assert contexts(keys, 1) == [S, "n7s0", E, E]
    assert contexts(keys, 2) == [S, S, "n8s1", E]


def test_first_row_of_the_table_with_a_positive_index_looks_at_the_end_of_the_table():
    """Position idx + offset is negative there, and iloc counts from the end of the table."""
    keys = [(7, 1), (7, 2), (9, 5), (9, 0)]                      # last row of the table has index 0
    assert contexts(keys, 0) == [S, "n9s0", "n7s2", E]           # left neighbor = LAST row of the table
    keys = [(7, 1), (7, 2), (9, 5), (9, 6)]                      # last row has another index
    assert contexts(keys, 0) == [S, E, "n7s2", E]
    keys = [(7, 2), (7, 3), (9, 0), (9, 1)]                      # both left offsets wrap: positions -2 and -1
    assert contexts(keys, 0) == ["n9s0", "n9s1", "n7s3", E]
