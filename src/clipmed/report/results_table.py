"""Results table (test and validation, Medication label) from saved bootstrap and ETUDE counts. stdlib only."""
import argparse
import re
import statistics

ARM_OF_PREFIX = {"clip": "released", "ctrl": "control", "treat": "A", "treatB": "B"}
ARM_ORDER = ["control", "A", "B", "released"]
METRICS = ["F1", "P", "R"]


def arm_of(model):
    """Arm of a run name such as ctrl_1337_test, treatB_1340_val, clip_test_dnote."""
    return ARM_OF_PREFIX[model.split("_")[0]]


def run_key(model):
    """Run name without the split: ctrl_1337_test and ctrl_1337_val give ctrl_1337."""
    return re.sub(r"_(test|val)$", "", model)


def prf(tp, fp, fn):
    return (tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0,
            2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)


def parse_bootstrap_output(text):
    """{"notes", "models", "gold", "rows": [(model, tp, fp, fn)], "arms": {metric: {arm: (point, lo, hi)}}}
    with the arm values as the strings printed in the report."""
    lines = text.splitlines()
    notes, models, gold = (int(x) for x in re.findall(r"\d+", lines[0]))
    out = {"notes": notes, "models": models, "gold": gold, "rows": [], "arms": {}}
    metric = None
    for line in lines[2:]:
        m = re.fullmatch(r"(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\d\.\d{4}", line)
        if m and metric is None:
            out["rows"].append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
            continue
        m = re.fullmatch(r"== (\S+): arm mean over \d+ seeds", line)
        if m:
            metric = m.group(1)
            out["arms"][metric] = {}
            continue
        m = re.fullmatch(r"(control|A|B|released)\s+(\d\.\d{4})\s+\[(\d\.\d{4}), (\d\.\d{4})\]", line)
        if m and metric:
            out["arms"][metric][m.group(1)] = (m.group(2), m.group(3), m.group(4))
    assert len(out["rows"]) == models, "model rows do not match the header"
    return out


def parse_etude_recount(text):
    """[(run name, tp, fp, fn)] from the Medication Pivot row of each `=== name ===` block."""
    out, name = [], None
    for line in text.splitlines():
        if line.startswith("=== ") and line.endswith(" ==="):
            name = line[4:-4]
        elif line.startswith("exact\tPivot\tMedication\t") and name:
            f = line.split("\t")
            out.append((name, int(float(f[5])), int(float(f[6])), int(float(f[8]))))   # TP, FP, (TN), FN
            name = None
    return out


def arm_summary(rows):
    """{arm: {"n", "P", "R", "F1" (means), "F1_sd" (sample SD, None for one model)}} from [(model, tp, fp, fn)]."""
    by_arm = {}
    for model, tp, fp, fn in rows:
        by_arm.setdefault(arm_of(model), []).append(prf(tp, fp, fn))
    out = {}
    for arm, vals in by_arm.items():
        f1 = [v[2] for v in vals]
        out[arm] = {"n": len(vals), "P": statistics.mean(v[0] for v in vals), "R": statistics.mean(v[1] for v in vals),
                    "F1": statistics.mean(f1), "F1_sd": statistics.stdev(f1) if len(f1) > 1 else None}
    return out


def fmt(x, digits=4):
    return "" if x is None else "%.*f" % (digits, x)


def results_table(boot, val_rows):
    """The table as Markdown text: one line per model, then one line per arm."""
    val = {run_key(name): prf(tp, fp, fn)[2] for name, tp, fp, fn in val_rows}
    test_arms, val_arms = arm_summary(boot["rows"]), arm_summary(val_rows)
    out = ["Medication label. Test set: %d notes, %d gold positives, %d models. Validation: F1 from the ETUDE Medication row."
           % (boot["notes"], boot["gold"], boot["models"]), "",
           "| model | arm | test TP | test FP | test FN | test P | test R | test F1 | validation F1 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for model, tp, fp, fn in boot["rows"]:
        p, r, f1 = prf(tp, fp, fn)
        out.append("| %s | %s | %d | %d | %d | %s | %s | %s | %s |" % (
            run_key(model), arm_of(model), tp, fp, fn, fmt(p), fmt(r), fmt(f1), fmt(val.get(run_key(model)))))
    out += ["", "| arm | models | test P | test R | test F1 | test F1 SD | test F1 95% CI | validation F1 | validation F1 SD |",
            "|---|---|---|---|---|---|---|---|---|"]
    for arm in ARM_ORDER:
        if arm not in test_arms:
            continue
        t, v = test_arms[arm], val_arms.get(arm, {})
        ci = boot["arms"].get("F1", {}).get(arm)
        out.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            arm, t["n"], fmt(t["P"]), fmt(t["R"]), fmt(t["F1"]), fmt(t["F1_sd"]),
            "[%s, %s]" % (ci[1], ci[2]) if ci else "", fmt(v.get("F1")), fmt(v.get("F1_sd"))))
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(prog="clipmed report results-table", description=__doc__.split("\n")[0])
    p.add_argument("--bootstrap", required=True, help="saved output of `clipmed stats bootstrap`")
    p.add_argument("--val-recount", required=True, help="saved ETUDE recount of the validation runs")
    p.add_argument("--out", default=None, help="also write the table to this file")
    a = p.parse_args(argv)
    with open(a.bootstrap, encoding="utf-8") as f:
        boot = parse_bootstrap_output(f.read())
    with open(a.val_recount, encoding="utf-8") as f:
        val_rows = parse_etude_recount(f.read())
    table = results_table(boot, val_rows)
    print(table)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(table + "\n")
