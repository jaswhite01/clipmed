"""Command dispatcher: python -m clipmed <group> <command> [args]."""
import importlib
import sys

COMMANDS = {
    ("stats", "bootstrap"): ("clipmed.stats.bootstrap", "main"),
    ("stats", "export-counts"): ("clipmed.stats.bootstrap", "main_export_counts"),
    ("stats", "changes"): ("clipmed.stats.changes", "main"),
    ("stats", "export-votes"): ("clipmed.stats.changes", "main_export_votes"),
    ("scoring", "export"): ("clipmed.scoring.etude_export", "main"),
    ("scoring", "recount"): ("clipmed.scoring.recount", "main"),
    ("scoring", "follow-labels"): ("clipmed.scoring.follow_labels", "main"),
    ("training", "control"): ("clipmed.training.run", "main_control"),
    ("training", "treat"): ("clipmed.training.run", "main_treat"),
    ("training", "convert"): ("clipmed.training.convert", "main"),
    ("predict", "split"): ("clipmed.prediction.predict", "main"),
    ("predict", "dummy"): ("clipmed.prediction.predict", "main_dummy"),
    ("labeling", "train-extra"): ("clipmed.labeling.train_extra", "main"),
    ("labeling", "sheet"): ("clipmed.labeling.sheet", "main"),
    ("labeling", "rebuild-sheet"): ("clipmed.labeling.sheet", "main_rebuild"),
    ("labeling", "review-rows"): ("clipmed.labeling.sheet", "main_review"),
    ("labeling", "calib-sheet"): ("clipmed.labeling.calib", "main_sheet"),
    ("labeling", "compare-calib"): ("clipmed.labeling.calib", "main_compare"),
    ("selection", "filter"): ("clipmed.selection.filter", "main"),
    ("selection", "bands"): ("clipmed.selection.bands", "main"),
    ("data", "build-rows"): ("clipmed.data.rows", "main_build"),
    ("data", "tokenize-rows"): ("clipmed.data.rows", "main_tokenize"),
    ("data", "check-split"): ("clipmed.data.rows", "main_check_split"),
    ("diagnostics", "rules"): ("clipmed.diagnostics.rules", "main"),
    ("diagnostics", "threshold-cost"): ("clipmed.diagnostics.threshold_cost", "main"),
    ("diagnostics", "row-stats"): ("clipmed.diagnostics.row_stats", "main"),
    ("report", "results-table"): ("clipmed.report.results_table", "main"),
}


def usage():
    lines = ["usage: python -m clipmed <group> <command> [args]", "commands:"]
    lines += ["  %s %s" % key for key in sorted(COMMANDS)]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) < 2 or tuple(argv[:2]) not in COMMANDS:
        print(usage(), file=sys.stderr)
        return 2
    module, func = COMMANDS[tuple(argv[:2])]
    result = getattr(importlib.import_module(module), func)(argv[2:])
    return 0 if result is None else result
