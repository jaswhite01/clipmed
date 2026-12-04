"""The released thresholds file and the label order it belongs to."""
import hashlib
import os

import pytest

np = pytest.importorskip("numpy")

import paths

THRESH = os.path.join(paths.CLIP, "clip_dnote_label_threshs.npy")
paths.require(THRESH, "released thresholds file (external/clip) not found; set CLIPMED_CLIP_DIR")
THRESH_SHA256 = "a3457519b7a81a4e211c19c9b86b76c5273274e2f0c6212a4cf25802ba8af5d1"
EXPECTED_VALUES = [0.44, 0.31, 0.24, 0.17, 0.46, 0.35, 0.43]
EXPECTED_ORDER = ["I-Imaging-related followup", "I-Appointment-related followup",
                  "I-Medication-related followups", "I-Procedure-related followup",
                  "I-Lab-related followup", "I-Case-specific instructions for patient",
                  "I-Other helpful contextual information"]
EXPECTED_NAMES = ["imaging", "appointment", "medication", "procedure", "lab",
                  "patient_instructions", "other"] 


@pytest.fixture(scope="module")
def clip_constants():
    pytest.importorskip("torch")
    paths.add_authors_path()
    import constants
    return constants


def test_threshold_file_is_the_one_we_used():
    with open(THRESH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == THRESH_SHA256


def test_threshold_values():
    assert np.allclose(np.load(THRESH), EXPECTED_VALUES, atol=1e-6)


def test_label_order(clip_constants):
    assert list(clip_constants.LABEL_TYPES) == EXPECTED_ORDER


def test_medication_index_and_threshold(clip_constants):
    i = clip_constants.LABEL_TYPES.index("I-Medication-related followups")
    assert i == 2
    assert np.load(THRESH)[i] == pytest.approx(0.24, abs=1e-6)


def test_column_names_match_exporter(clip_constants):
    names = [clip_constants.label2abbrev[l].lower().replace(" ", "_")
             for l in clip_constants.LABEL_TYPES]
    assert names == EXPECTED_NAMES
