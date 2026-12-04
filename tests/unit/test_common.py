"""Unit tests of clipmed.common (stdlib parts). Invented text only."""
import hashlib
import random
import sys

import pytest

from clipmed.common import io, labels, metrics, patterns, rowids, sampling, tokens

NAN = float("nan")


# tokens: one test per variant, including the quirks

def test_parse_tokens_strict():
    assert tokens.parse_tokens("['zorb', 'flim', 3]") == ["zorb", "flim", "3"]
    with pytest.raises((ValueError, SyntaxError)):
        tokens.parse_tokens("zorb flim")


def test_tokens_or_split():
    assert tokens.tokens_or_split("['Zorb', 'flim']") == ["Zorb", "flim"]
    assert tokens.tokens_or_split("Zorb flim") == ["Zorb", "flim"]
    assert tokens.tokens_or_split(NAN) == ["nan"]          # quirk kept: NaN becomes a token
    assert tokens.tokens_or_split(" ['a']") == ["['a']"]


def test_tokens_lower():
    assert tokens.tokens_lower("['Zorb', 'FLIM']") == ["zorb", "flim"]
    assert tokens.tokens_lower("Zorb FLIM") == ["zorb", "flim"]
    with pytest.raises(AttributeError):
        tokens.tokens_lower(NAN)


def test_sentence_text():
    assert tokens.sentence_text("['zorb', 'flim']") == "zorb flim"
    # Python < 3.10 literal_eval rejects a leading space, so the raw string comes back.
    want = "  ['zorb', 5]" if sys.version_info < (3, 10) else "zorb 5"
    assert tokens.sentence_text("  ['zorb', 5]") == want
    assert tokens.sentence_text("[zorb flim") == "[zorb flim"
    assert tokens.sentence_text("zorb flim") == "zorb flim"
    assert tokens.sentence_text(NAN) == ""
    assert tokens.sentence_text(None) == ""
    assert tokens.sentence_text(12) == "12"


def test_sentence_text_isna_agrees_with_pandas():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    for x in ["a", "", "[", 0, 1.5, NAN, None, np.nan, np.float32("nan"), np.float64(2.0)]:
        assert tokens._isna(x) == bool(pd.isna(x)), repr(x)


# patterns

@pytest.mark.parametrize("name, sentence", [
    ("duration", "zorbex for the next 5 days"),
    ("x_duration", "flimol x 7 d"),
    ("until", "quaxin until seen"),
    ("restart", "Resume tavimab"),
    ("taper", "tapering mepozole"),
    ("stop_hold", "hold drunex"),
    ("start", "began silkamine"),
    ("dose_change", "vornil was titrated"),
    ("take_dose", "take pletin 5 mg"),
])
def test_each_pattern_hits(name, sentence):
    assert name in patterns.match_groups(sentence)


def test_patterns_order_case_and_dc():
    assert list(patterns.NINE_PATTERNS) == ["duration", "x_duration", "until", "restart", "taper",
                                            "stop_hold", "start", "dose_change", "take_dose"]
    assert patterns.match_groups("zorb flim quax") == []
    assert patterns.match_groups("D/C zorbex") == ["stop_hold"]            # d/c counts as stop
    assert patterns.match_groups("STOP zorbex UNTIL seen") == ["until", "stop_hold"]  # dictionary order


def test_rule_sets():
    assert list(patterns.RULE_SETS) == ["old_any", "verb_only", "evidence_only", "verb+evidence",
                                        "duration+evid", "new_any"]
    got = {k: fn("start zorbex 5 mg") for k, fn in patterns.RULE_SETS.items()}
    assert got == {"old_any": True, "verb_only": True, "evidence_only": True, "verb+evidence": True,
                   "duration+evid": False, "new_any": True}
    got = {k: fn("zorbex until seen") for k, fn in patterns.RULE_SETS.items()}
    assert got == {"old_any": True, "verb_only": False, "evidence_only": False, "verb+evidence": False,
                   "duration+evid": False, "new_any": False}
    assert patterns.RULE_SETS["duration+evid"]("zorbex bid x 3 days")
    assert all(isinstance(fn("zorb"), bool) for fn in patterns.RULE_SETS.values())


# metrics

def test_confusion():
    assert metrics.confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1]) == (2, 1, 1, 1)
    assert metrics.confusion([], []) == (0, 0, 0, 0)


def test_prf_counts_zero_denominators_give_zero():
    assert metrics.prf_counts(0, 0, 0) == (0.0, 0.0, 0.0)
    assert metrics.prf_counts(2, 1, 1) == (2 / 3, 2 / 3, 4 / 6)
    assert metrics.f1_counts(170, 98, 69) == 340 / 507


def test_prf_nan():
    p, r, f = metrics.prf_nan(0, 0, 0)
    assert p != p and r != r and f != f
    p, r, f = metrics.prf_nan(0, 3, 2)
    assert (p, r) == (0.0, 0.0) and f != f
    assert metrics.prf_nan(2, 1, 1) == (2 / 3, 2 / 3, 2 * (2 / 3) * (2 / 3) / (2 / 3 + 2 / 3))


# sampling

def reference_reservoir(stream, n, seed):
    rng, sample = random.Random(seed), []
    for i, row in enumerate(stream):
        if i < n:
            sample.append(row)
        else:
            j = rng.randint(0, i)
            if j < n:
                sample[j] = row
    return sample


@pytest.mark.parametrize("size", [3, 5, 40])
def test_reservoir_sample(size):
    got = sampling.reservoir_sample(iter(range(size)), 5, 1337)
    assert got == reference_reservoir(range(size), 5, 1337)
    assert len(got) == min(size, 5) and len(set(got)) == len(got)


def test_reservoir_sample_seed_matters():
    a = sampling.reservoir_sample(range(200), 5, 1337)
    assert a == sampling.reservoir_sample(range(200), 5, 1337)
    assert a != sampling.reservoir_sample(range(200), 5, 1338)


# rowids

def test_parse_row_id():
    assert rowids.parse_row_id("12:3") == (12, 3)
    assert rowids.parse_row_id("12_3") == (12, 3)
    with pytest.raises(ValueError):
        rowids.parse_row_id("12:3:00")


def test_decode_excel_row_id():
    d = rowids.decode_excel_row_id
    assert d(" 12:3 ") == (12, 3)
    assert d("12_3") == (12, 3)
    assert d("12:03:00") == (12, 3)
    assert d("1:05 PM") == (13, 5)
    assert d("1/2/1900 3:07") == (2 * 24 + 3, 7)    # Excel date form: days since 1899-12-31, in hours
    assert d("1/1/1900 12:30:00 AM") == (24, 30)
    assert d("zorb") is None


def test_guard():
    assert rowids.guard("=zorb") == " =zorb"
    assert rowids.guard("-zorb") == " -zorb"
    assert rowids.guard("zorb") == "zorb"
    assert rowids.guard("") == ""


# labels, io

def test_labels_derived_names():
    assert labels.LABEL_COLS == ["imaging", "appointment", "medication", "procedure", "lab",
                                 "patient_instructions", "other"]
    assert labels.ETUDE_ATTR["patient_instructions"] == "Patient_Instructions"
    assert labels.ETUDE_ATTR["medication"] == "Medication"
    assert labels.MED_INDEX == 2 and labels.LABEL_TYPES[2] == labels.MED_LABEL
    assert labels.OFFSET == 1000000


def test_sha256(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"zorb" * 1000)
    assert io.sha256(str(p)) == hashlib.sha256(b"zorb" * 1000).hexdigest()
