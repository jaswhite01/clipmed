"""Characterization: building the test dataset from test.csv before training does not change later training state.

Control read the real test file there, the treatment arms a link to val.csv. Needs torch."""
import random

import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

import paths
import synth

paths.add_authors_path()
from neural_baselines import SentDataset, SentEvalDataset  # noqa: E402


def rng_state():
    return (random.getstate(), np.random.get_state()[1].tobytes(), np.random.get_state()[2],
            torch.get_rng_state().numpy().tobytes())


@pytest.mark.parametrize("build", [
    lambda path: SentDataset(path, "multilabel"),
    lambda path: SentEvalDataset(path, "multilabel", n_context_sentences=2, doc_position=False),
])
def test_building_a_dataset_draws_no_random_numbers_and_builds_no_vocabulary(tmp_path, build):
    path = str(tmp_path / "test.csv")
    synth.write_sentence_csv(path, synth.gold_table(3, 4, seed=2), blank_rows=(5,))
    random.seed(11), np.random.seed(11), torch.manual_seed(11)       # as transformers.set_seed does
    before = rng_state()
    ds = build(path)
    assert rng_state() == before
    assert len(ds) == 11                                             # 12 rows, one without a sentence
    assert ds.word2ix == {"<PAD>": 0} and ds.ix2word == {} and len(ds.tok_cnt) == 0
    assert ds.sents.index.tolist() == list(range(11))


def test_the_content_of_the_file_does_not_change_the_generator_state(tmp_path):
    """Control (real test file) and treatment (validation stand-in) read different files here;
    the state after construction is the same for both."""
    states = []
    for seed, n_notes in ((2, 3), (9, 6)):
        path = str(tmp_path / ("test_%d.csv" % seed))
        synth.write_sentence_csv(path, synth.gold_table(n_notes, 4, seed=seed))
        random.seed(11), np.random.seed(11), torch.manual_seed(11)
        SentEvalDataset(path, "multilabel", n_context_sentences=2)
        states.append(rng_state())
    assert states[0] == states[1]
