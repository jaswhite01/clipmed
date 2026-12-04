"""Check that labels line up from the input CSV through predictions to the ETUDE XML."""
import argparse
import ast
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from clipmed.common.labels import ETUDE_ATTR, LABEL_COLS, LABEL_TYPES

# CLIP label string, predictions column suffix, ETUDE attribute name
LABELS = [(t, c, ETUDE_ATTR[c]) for t, c in zip(LABEL_TYPES, LABEL_COLS)]


def fail(msg):
    print("SMOKE CHECK FAILED:", msg)
    sys.exit(1)


def read_xml(folder):
    """{(note file stem, start): {attribute: bool}} for every SENTENCE element in every XML file."""
    out = {}
    files = sorted(Path(folder).glob("*.xml"))
    if not files:
        fail(f"no .xml files in {folder}")
    for f in files:
        for el in ET.parse(f).getroot().iter("SENTENCE"):
            out[(f.stem, int(el.attrib["start"]))] = {a: el.attrib.get(a) == "true" for _, _, a in LABELS}
    return out


def check_gold_link(inp, pred):
    """Link 1: input labels == predictions gold_* columns."""
    known = {l for l, _, _ in LABELS}
    expected = {}
    for r in inp.itertuples():
        labs = ast.literal_eval(r.labels) if isinstance(r.labels, str) else []
        unknown = set(labs) - known
        if unknown:
            fail(f"unknown label string(s) in the input csv: {sorted(unknown)}")
        expected[(str(r.doc_id), int(r.sent_index))] = set(labs)
    bad = 0
    for r in pred.itertuples():
        exp = expected.get((str(r.doc_id), int(r.sent_index)))
        if exp is None:
            fail(f"prediction row {(r.doc_id, r.sent_index)} is not in the input csv")
        for label, col, _ in LABELS:
            if bool(getattr(r, "gold_" + col)) != (label in exp):
                bad += 1
    if bad:
        fail(f"{bad} gold_* values differ from the input csv labels")


def check_xml_link(pred, etude_dir, side, prefix):
    """Links 2 and 3: XML contents equal the gold / predicted labels under union-mode selection; returns the sentences checked."""
    xml = read_xml(Path(etude_dir) / side)
    stems = {k[0] for k in xml}
    ids = {str(d) for d in pred.doc_id}
    if not stems <= ids:
        fail(f"{side} XML file names {sorted(stems)[:5]} are not doc ids {sorted(ids)[:5]}")
    seen = set()
    for r in pred.itertuples():
        key = (str(r.doc_id), int(r.sent_index))
        vals = {a_: bool(getattr(r, prefix + c)) for _, c, a_ in LABELS}
        present = any(bool(getattr(r, "gold_" + c)) or bool(getattr(r, "pred_" + c)) for _, c, _ in LABELS)
        if present:
            if key not in xml:
                fail(f"{side}: row {key} should be written (union mode) but is missing")
            if xml[key] != vals:
                fail(f"{side}: row {key} attributes {xml[key]} differ from the {prefix[:-1]} labels {vals}")
            seen.add(key)
        elif key in xml:
            fail(f"{side}: row {key} has no gold or predicted label but was written")
    extra = set(xml) - seen
    if extra:
        fail(f"{side}: {len(extra)} XML sentences are not rows of the predictions file")
    return len(seen)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="clipmed scoring follow-labels", description=__doc__.split("\n")[0])
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--etude-dir", required=True)
    a = ap.parse_args(argv)

    inp = pd.read_csv(a.input_csv)
    pred = pd.read_csv(a.predictions)
    print(f"input rows {len(inp)}, prediction rows {len(pred)}")
    check_gold_link(inp, pred)
    print("link 1 OK: predictions gold_* columns equal the input csv labels")
    for side, prefix in (("reference", "gold_"), ("system", "pred_")):
        n = check_xml_link(pred, a.etude_dir, side, prefix)
        print(f"link OK: {side} XML has {n} sentences, attributes equal the {prefix[:-1]} labels")
    print("SMOKE CHECK OK")
