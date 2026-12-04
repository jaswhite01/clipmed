"""Write ETUDE reference and system XML (one file per note) from a predictions file."""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import pandas as pd

from clipmed.common.labels import ETUDE_ATTR, LABEL_COLS

FLAG_COLS = [s + "_" + l for s in ("gold", "pred") for l in LABEL_COLS]
SIDES = (("gold", "reference"), ("pred", "system"))


def build_tree(rows, side):
    """ClipNote/TAGS/SENTENCE tree for the rows of one note; side is "gold" or "pred"."""
    root = ET.Element("ClipNote")
    tags = ET.SubElement(root, "TAGS")
    for r in rows.itertuples(index=False):
        attrs = {"start": str(int(r.sent_index)), "end": str(int(r.sent_index) + 1)}
        for l in LABEL_COLS:
            attrs[ETUDE_ATTR[l]] = "true" if getattr(r, side + "_" + l) == 1 else "false"
        ET.SubElement(tags, "SENTENCE", attrs)
    return ET.ElementTree(root)


def select_rows(df, mode):
    """Rows to write: "all", or "union" (rows with any gold or predicted label, the same set for both files)."""
    keep = df if mode == "all" else df[df[FLAG_COLS].sum(axis=1) > 0]
    for c in FLAG_COLS:
        assert keep[c].sum() == df[c].sum(), "a positive was dropped: " + c
    return keep


def limit_notes(df, max_notes):
    """(sorted note ids, rows), cut to the first max_notes notes if given."""
    doc_ids = sorted(df["doc_id"].unique())
    if max_notes:
        doc_ids = doc_ids[:max_notes]
        df = df[df["doc_id"].isin(doc_ids)]
    return doc_ids, df


def export(predictions, out_dir, mode="union", max_notes=None):
    """Write reference/<doc>.xml, system/<doc>.xml and export_manifest.json; return the manifest."""
    df = pd.read_csv(predictions, usecols=["doc_id", "sent_index"] + FLAG_COLS)   # the text column is never loaded
    doc_ids, df = limit_notes(df, max_notes)
    keep = select_rows(df, mode)
    for side, folder in SIDES:
        os.makedirs(os.path.join(out_dir, folder), exist_ok=True)
        for d in doc_ids:
            rows = keep[keep["doc_id"] == d].sort_values("sent_index")
            build_tree(rows, side).write(os.path.join(out_dir, folder, "%s.xml" % d),
                                         encoding="utf-8", xml_declaration=True)
    manifest = {"mode": mode, "notes": len(doc_ids),
                "rows_total": int(len(df)), "rows_written": int(len(keep))}
    with open(os.path.join(out_dir, "export_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(prog="clipmed scoring export", description=__doc__.split("\n")[0])
    p.add_argument("--predictions", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", choices=["union", "all"], default="union",
                   help="union: sentences with any gold or predicted label, same set in both files")
    p.add_argument("--max-notes", type=int, default=None, help="first N notes only (timing tests)")
    args = p.parse_args(argv)
    m = export(args.predictions, args.out_dir, args.mode, args.max_notes)
    print("notes:", m["notes"], "| rows written:", m["rows_written"], "of", m["rows_total"])
