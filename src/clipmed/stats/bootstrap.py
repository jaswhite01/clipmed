"""Paired note-level bootstrap of the CLIP test set (Medication label)."""
import argparse
import csv
import glob
import os

import numpy as np
import pandas as pd

from clipmed.common.bootstrap import note_weights, percentile_ci

SEEDS = [1337, 1338, 1339, 1340, 1341]
ARMS = {
    "control": [f"ctrl_{s}_test" for s in SEEDS],
    "A": [f"treat_{s}_test" for s in SEEDS],
    "B": [f"treatB_{s}_test" for s in SEEDS],
}
RELEASED = "clip_test_dnote"
N_BOOT = 10000
RNG_SEED = 1337
SCHEME = "generator_multinomial"
COUNT_COLS = ["tp", "fp", "fn"]


def model_names(arms=ARMS, released=RELEASED):
    """Released model first, then the arms in dictionary order."""
    return [released] + [n for grp in arms.values() for n in grp]


def find_predictions(results_dir, folder):
    """The one *predictions*.csv in results_dir/folder."""
    paths = glob.glob(os.path.join(results_dir, folder, "*predictions*.csv"))
    assert len(paths) == 1, (folder, paths)
    return paths[0]


def read_predictions(path):
    return pd.read_csv(path, usecols=["doc_id", "gold_medication", "pred_medication"])


def per_note_counts(df, folder=""):
    """tp, fp, fn per note (index doc_id, sorted). Values must be 0 or 1."""
    df = df[["doc_id", "gold_medication", "pred_medication"]].copy()
    g, p = df["gold_medication"], df["pred_medication"]
    assert set(g.unique()) <= {0, 1} and set(p.unique()) <= {0, 1}, folder
    g, p = g.astype(int), p.astype(int)
    df["tp"] = ((g == 1) & (p == 1)).astype(int)
    df["fp"] = ((g == 0) & (p == 1)).astype(int)
    df["fn"] = ((g == 1) & (p == 0)).astype(int)
    return df.groupby("doc_id")[COUNT_COLS].sum().sort_index()


def stack_counts(counts, names):
    """(M, N, 3) array of tp, fp, fn; all models must have the same notes and the same total of gold positives."""
    docs = counts[names[0]].index
    for n in names:
        assert counts[n].index.equals(docs), f"{n}: different notes"
    arr = np.stack([counts[n][COUNT_COLS].to_numpy() for n in names])
    assert len({(arr[m, :, 0] + arr[m, :, 2]).sum() for m in range(len(names))}) == 1, \
        "gold positives differ between models"
    return arr


def load_counts(results_dir, names):
    counts = {n: per_note_counts(read_predictions(find_predictions(results_dir, n)), n) for n in names}
    return stack_counts(counts, names)


def metrics(tp, fp, fn):
    """F1, P, R on arrays of counts; a zero denominator gives 0."""
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / np.maximum(tp + fn, 1)
    return {"F1": f1, "P": prec, "R": rec}


def point_metrics(arr):
    """Totals (M, 3) and the metrics of each model on all notes."""
    tot = arr.sum(axis=1)
    return tot, metrics(tot[:, 0], tot[:, 1], tot[:, 2])


def boot_metrics(arr, W):
    """Metrics of each model on each resample; every value has shape (B, M)."""
    tot_b = np.einsum("bn,mnk->bmk", W, arr)
    return metrics(tot_b[..., 0], tot_b[..., 1], tot_b[..., 2])


def report_lines(names, arr, W, arms=ARMS, released=RELEASED, n_boot=N_BOOT, seed=RNG_SEED):
    """Every printed line, in order. `arms` needs control, A and B."""
    M, N, _ = arr.shape
    idx = {n: i for i, n in enumerate(names)}
    tot, point = point_metrics(arr)
    out = [f"notes {N} | models {M} | gold positives {int(tot[0, 0] + tot[0, 2])}",
           "model              TP   FP   FN     F1"]
    for n in names:
        i = idx[n]
        out.append(f"{n:<18} {int(tot[i,0]):>4} {int(tot[i,1]):>4} {int(tot[i,2]):>4}  {point['F1'][i]:.4f}")

    boot = boot_metrics(arr, W)

    def arm_vals(table, group):
        cols = [idx[n] for n in group]
        return table[:, cols].mean(axis=1)

    out += ["", f"bootstrap: {n_boot} resamples of notes, seed {seed}, 95% percentile CI"]
    for metric in ("F1", "P", "R"):
        out += ["", f"== {metric}: arm mean over 5 seeds"]
        arm_boot, arm_pt = {}, {}
        for arm, group in arms.items():
            arm_boot[arm] = arm_vals(boot[metric], group)
            arm_pt[arm] = np.mean([point[metric][idx[n]] for n in group])
            lo, hi = percentile_ci(arm_boot[arm])
            out.append(f"{arm:<8} {arm_pt[arm]:.4f}  [{lo:.4f}, {hi:.4f}]")
        rel_b = boot[metric][:, idx[released]]
        lo, hi = percentile_ci(rel_b)
        out.append(f"released {point[metric][idx[released]]:.4f}  [{lo:.4f}, {hi:.4f}]")
        out.append(f"-- {metric} differences (point, 95% CI, share of resamples > 0)")
        for a, b in (("A", "control"), ("B", "control"), ("B", "A")):
            d = arm_boot[a] - arm_boot[b]
            lo, hi = percentile_ci(d)
            out.append(f"{a} - {b:<8} {arm_pt[a]-arm_pt[b]:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {np.mean(d > 0):.3f}")
        d = arm_boot["control"] - rel_b
        lo, hi = percentile_ci(d)
        out.append(f"control - released {arm_pt['control']-point[metric][idx[released]]:+.4f}"
                   f"  [{lo:+.4f}, {hi:+.4f}]  {np.mean(d > 0):.3f}")
    return out


def run(arr, names, arms=ARMS, released=RELEASED, n_boot=N_BOOT, seed=RNG_SEED):
    W = note_weights(arr.shape[1], n_boot, seed, SCHEME)
    return report_lines(names, arr, W, arms, released, n_boot, seed)


# Count table: tp, fp, fn per model and note; notes appear as their rank in sorted doc_id order, no ids or text.

def write_count_table(path, names, arr):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "note_rank"] + COUNT_COLS)
        for m, name in enumerate(names):
            for j in range(arr.shape[1]):
                w.writerow([name, j] + [int(v) for v in arr[m, j]])


def read_count_table(path):
    """(names in file order, (M, N, 3) integer array)."""
    df = pd.read_csv(path)
    names = list(dict.fromkeys(df["model"]))
    counts = {n: df[df["model"] == n].set_index("note_rank")[COUNT_COLS].sort_index() for n in names}
    return names, stack_counts(counts, names)


def main(argv=None):
    p = argparse.ArgumentParser(prog="clipmed stats bootstrap", description=__doc__.split("\n")[0])
    p.add_argument("results_dir", nargs="?", default="~/results")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=RNG_SEED)
    p.add_argument("--from-counts", default=None, help="read a count table instead of results_dir")
    args = p.parse_args(argv)
    if args.from_counts:
        names, arr = read_count_table(args.from_counts)
        assert names == model_names(), "count table has other models or another order"
    else:
        names = model_names()
        arr = load_counts(os.path.expanduser(args.results_dir), names)
    print("\n".join(run(arr, names, n_boot=args.n_boot, seed=args.seed)))


def main_export_counts(argv=None):
    p = argparse.ArgumentParser(prog="clipmed stats export-counts",
                                description="Write the per-note count table (no text, no note ids).")
    p.add_argument("results_dir")
    p.add_argument("out_csv")
    args = p.parse_args(argv)
    names = model_names()
    arr = load_counts(os.path.expanduser(args.results_dir), names)
    write_count_table(args.out_csv, names, arr)
    print(f"wrote {args.out_csv}: models {arr.shape[0]} | notes {arr.shape[1]} | rows {arr.shape[0] * arr.shape[1]}")
