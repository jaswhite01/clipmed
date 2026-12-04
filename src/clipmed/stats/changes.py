"""Count how Medication predictions change between the control and one treatment arm. stdlib only."""
import argparse
import csv
from collections import Counter

VOTE_HEADER = ["gold", "votes_control", "votes_A", "votes_B", "n_rows"]


def load_predictions(path):
    """{(doc_id, sent_index) as strings: (gold, pred)}. A repeated key overwrites the earlier one."""
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["doc_id"], r["sent_index"])
            rows[key] = (int(float(r["gold_medication"])), int(float(r["pred_medication"])))
    return rows


def stack(paths):
    """(sorted keys, gold per row, predictions as seeds x rows). All files must
    have the same rows and the same gold labels."""
    runs = [load_predictions(p) for p in paths]
    keys = sorted(runs[0])
    for p, r in zip(paths, runs):
        if set(r) != set(keys):
            raise SystemExit(f"row set differs in {p}")
    gold = [runs[0][k][0] for k in keys]
    for p, r in zip(paths, runs):
        if any(r[k][0] != g for k, g in zip(keys, gold)):
            raise SystemExit(f"gold labels differ in {p}")
    preds = [[r[k][1] for k in keys] for r in runs]
    return keys, gold, preds


def votes(preds):
    """Positive votes per row from a seeds x rows table."""
    return [sum(col) for col in zip(*preds)]


def majority(vote_counts, n_seeds):
    return [v * 2 > n_seeds for v in vote_counts]


def unstable(vote_counts, n_seeds):
    """Rows where the seeds of one condition disagree."""
    return [0 < v < n_seeds for v in vote_counts]


def change_counts(gold, cpos, apos, g):
    """The four cells for rows with gold == g."""
    cells = {"n": 0, "both_pos": 0, "both_neg": 0, "c_only": 0, "a_only": 0}
    for gg, c, a in zip(gold, cpos, apos):
        if gg != g:
            continue
        cells["n"] += 1
        cells["both_pos" if c and a else "both_neg" if not c and not a else "c_only" if c else "a_only"] += 1
    return cells


def report_lines(name, gold, votes_c, n_c, votes_a, n_a):
    """The 15 printed lines."""
    cpos, apos = majority(votes_c, n_c), majority(votes_a, n_a)
    out = [f"rows {len(gold)} | gold Medication {sum(gold)} | seeds control {n_c}, {name} {n_a}"]
    for g, label in ((1, "gold positive"), (0, "gold negative")):
        c = change_counts(gold, cpos, apos, g)
        out += ["", f"{label} ({c['n']} rows), majority vote",
                f"  both predict Medication {c['both_pos']} | both predict not {c['both_neg']}",
                f"  control only predicts Medication {c['c_only']} | {name} only predicts Medication {c['a_only']}"]
        if g == 1:
            out.append(f"  -> false negatives fixed by {name}: {c['a_only']}; true positives lost: {c['c_only']}")
        else:
            out.append(f"  -> false positives removed by {name}: {c['c_only']}; false positives added: {c['a_only']}")
    uc, ua = unstable(votes_c, n_c), unstable(votes_a, n_a)
    changed = [c != a for c, a in zip(cpos, apos)]
    out += ["", "seed disagreement (rows where seeds within a condition disagree)",
            f"  control {sum(uc)} | {name} {sum(ua)}",
            f"  of the majority-vote changes above, rows unstable in control or {name}: "
            f"{sum(1 for ch, c, a in zip(changed, uc, ua) if ch and (c or a))} of {sum(changed)}"]
    return out


def compare_files(control_paths, arm_paths):
    """(gold, votes_control, n_control, votes_arm, n_arm) after the consistency checks."""
    keys_c, gold_c, pc = stack(control_paths)
    keys_a, gold_a, pa = stack(arm_paths)
    if keys_c != keys_a or gold_c != gold_a:
        raise SystemExit("control and arm cover different rows or gold labels")
    return gold_c, votes(pc), len(pc), votes(pa), len(pa)


# Vote table: counts only, no ids, no text, no row order.

def vote_table(gold, votes_c, votes_a, votes_b):
    """Sorted [(gold, votes_control, votes_A, votes_B, n_rows)]."""
    return [k + (n,) for k, n in sorted(Counter(zip(gold, votes_c, votes_a, votes_b)).items())]


def write_vote_table(path, table):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(VOTE_HEADER)
        w.writerows(table)


def read_vote_table(path):
    """(gold, votes_control, votes_A, votes_B), one entry per row of the split."""
    cols = ([], [], [], [])
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for col, key in zip(cols, VOTE_HEADER[:4]):
                col.extend([int(r[key])] * int(r["n_rows"]))
    return cols


def main(argv=None):
    ap = argparse.ArgumentParser(prog="clipmed stats changes", description=__doc__.split("\n")[0])
    ap.add_argument("--control", nargs="+")
    ap.add_argument("--arm", nargs="+")
    ap.add_argument("--name", default="arm")
    ap.add_argument("--from-votes", default=None,
                    help="read a vote table instead of prediction files; --name must be A or B")
    ap.add_argument("--seeds", type=int, default=5, help="seeds per condition (with --from-votes)")
    a = ap.parse_args(argv)
    if a.from_votes:
        if a.name not in ("A", "B"):
            ap.error("--from-votes needs --name A or --name B")
        gold, vc, va, vb = read_vote_table(a.from_votes)
        lines = report_lines(a.name, gold, vc, a.seeds, va if a.name == "A" else vb, a.seeds)
    else:
        if not a.control or not a.arm:
            ap.error("the following arguments are required: --control, --arm")
        gold, vc, nc, va, na = compare_files(a.control, a.arm)
        lines = report_lines(a.name, gold, vc, nc, va, na)
    print("\n".join(lines))


def main_export_votes(argv=None):
    ap = argparse.ArgumentParser(prog="clipmed stats export-votes",
                                 description="Write the vote table (counts only; no ids, no text).")
    ap.add_argument("--control", nargs="+", required=True)
    ap.add_argument("--arm-a", nargs="+", required=True)
    ap.add_argument("--arm-b", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gold, vc, nc, va, na = compare_files(a.control, a.arm_a)
    gold_b, vc_b, _, vb, nb = compare_files(a.control, a.arm_b)
    assert gold == gold_b and vc == vc_b
    table = vote_table(gold, vc, va, vb)
    write_vote_table(a.out, table)
    print(f"wrote {a.out}: rows {len(gold)} | distinct vote patterns {len(table)} | seeds {nc}, {na}, {nb}")
