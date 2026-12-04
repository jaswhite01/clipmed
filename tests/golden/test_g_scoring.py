"""Golden checks against numbers/etude_recount_test.txt, etude_recount_val.txt and compare.txt.

Each saved block holds ETUDE's seven TP/FP/FN triples; fed through clipmed.scoring.recount they must give the
saved "micro P / R / F1" line as the same string. The macro line is recomputed as 2PR/(P+R) from ETUDE's
unsaved F1 column and compared to 1e-12 (an assumption about ETUDE's formula that the saved Medication rows support)."""
import ast
import io
import re

import pytest

pd = pytest.importorskip("pandas")

from paths import NUMBERS, read_text
from clipmed.common.labels import ETUDE_ATTR, LABEL_COLS
from clipmed.scoring import recount as rc


def blocks(name):
    """[{name, rows_written, rows_total, med_row, counts{label: (direct, etude)}, micro, macro}]"""
    out, pending_notes = [], None
    for line in read_text(NUMBERS, name).splitlines():
        if line.startswith("notes:"):
            pending_notes = [int(x) for x in re.findall(r"\d+", line)]
        elif line.startswith("==="):
            out.append({"name": line.strip("= "), "notes": pending_notes, "counts": {}})
            pending_notes = None
        elif line.startswith("exact\tPivot\tMedication"):
            out[-1]["med_row"] = line.split("\t")
        elif line.split(" ")[0] in LABEL_COLS and "{" in line:
            label = line.split(" ")[0]
            dicts = [ast.literal_eval(d) for d in re.findall(r"\{[^}]*\}", line)]
            out[-1]["counts"][label] = dicts
            out[-1].setdefault("status", []).append(line.rsplit(" ", 1)[1])
        elif line.startswith("micro P / R / F1:"):
            out[-1]["micro"] = line
        elif line.startswith("labels with undefined F1:"):
            out[-1]["macro"] = line
        elif line in ("ALL MATCH", "SOMETHING DIFFERS"):
            out[-1]["verdict"] = line
    return out


def pivot_from(counts):
    rows = []
    for l in LABEL_COLS:
        c = counts[l][1]
        p = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else float("nan")
        r = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else float("nan")
        f1 = 2 * p * r / (p + r) if p + r else float("nan")
        rows.append({"Class": ETUDE_ATTR[l], "TP": float(c["TP"]), "FP": float(c["FP"]), "FN": float(c["FN"]), "F1": f1})
    return pd.DataFrame(rows).set_index("Class")


def printed(*args):
    buf = io.StringIO()
    print(*args, file=buf)
    return buf.getvalue().rstrip("\n")


TEST, VAL = blocks("etude_recount_test.txt"), blocks("etude_recount_val.txt")


def test_block_counts_and_names():
    assert len(TEST) == 16 and len(VAL) == 15
    assert TEST[0]["name"] == "clip_test_dnote"
    assert all(b["name"].endswith("_test") for b in TEST[1:]) and all(b["name"].endswith("_val") for b in VAL)
    for b in TEST + VAL:
        assert list(b["counts"]) == LABEL_COLS and b["verdict"] == "ALL MATCH" and b["status"] == ["match"] * 7
        assert all(direct == etude for direct, etude in b["counts"].values())


@pytest.mark.parametrize("b", TEST + VAL, ids=lambda b: b["name"])
def test_micro_and_macro_lines(b):
    e = pivot_from(b["counts"])
    assert printed("micro P / R / F1:", *rc.micro(e)) == b["micro"]            # exact string
    n_undefined, mean = rc.macro_f1(e)
    saved_n, saved_mean = re.match(r"labels with undefined F1: (\d+) \| macro F1 \(mean of per-label F1\): (\S+)", b["macro"]).groups()
    assert n_undefined == int(saved_n)
    assert abs(mean - float(saved_mean)) < 1e-12


@pytest.mark.parametrize("b", TEST + VAL, ids=lambda b: b["name"])
def test_medication_row(b):
    row = b["med_row"]
    tp, fp, tn, fn = (float(x) for x in row[5:9])
    med = b["counts"]["medication"][0]
    assert (tp, fp, fn) == (med["TP"], med["FP"], med["FN"])
    p, r = tp / (tp + fp), tp / (tp + fn)
    assert abs(float(row[9]) - p) < 1e-12 and abs(float(row[10]) - r) < 1e-12
    assert abs(float(row[11]) - 2 * p * r / (p + r)) < 1e-12
    if b["notes"]:                                         # test file only: the export line precedes the block
        n_notes, written, total = b["notes"]
        assert n_notes == 100 and total == 15591
        assert tp + fp + tn + fn == written                # ETUDE saw exactly the exported rows


def test_test_blocks_agree_with_bootstrap_output():
    saved = {l.split()[0]: tuple(int(x) for x in l.split()[1:4])
             for l in read_text(NUMBERS, "bootstrap_output.txt").splitlines()[2:18]}
    for b in TEST:
        med = b["counts"]["medication"][0]
        assert saved[b["name"]] == (med["TP"], med["FP"], med["FN"])


def test_compare_txt():
    lines = read_text(NUMBERS, "compare.txt").splitlines()
    counts = {l.split(" ")[0]: [ast.literal_eval(d) for d in re.findall(r"\{[^}]*\}", l)] for l in lines[1:8]}
    e = pivot_from(counts)
    assert printed("micro P / R / F1:", *rc.micro(e)) == lines[9]
    n_undefined, mean = rc.macro_f1(e)
    assert printed("labels with undefined F1:", n_undefined, "| macro F1 (mean of per-label F1):", mean) == lines[10]
