"""Golden check of report/results_table.py: the table recomputed from numbers/bootstrap_output.txt and
numbers/etude_recount_val.txt must equal the saved report (arm means). stdlib only."""
from paths import NUMBERS, read_text, run_new
from clipmed.report import results_table as rt

BOOT = rt.parse_bootstrap_output(read_text(NUMBERS, "bootstrap_output.txt"))
VAL = rt.parse_etude_recount(read_text(NUMBERS, "etude_recount_val.txt"))


def test_parsed_shapes():
    assert (BOOT["notes"], BOOT["models"], BOOT["gold"]) == (100, 16, 239)
    assert len(BOOT["rows"]) == 16 and BOOT["rows"][0] == ("clip_test_dnote", 166, 93, 73)
    assert all(tp + fn == 239 for _, tp, _, fn in BOOT["rows"])
    assert sorted(BOOT["arms"]) == ["F1", "P", "R"] and all(len(v) == 4 for v in BOOT["arms"].values())
    assert len(VAL) == 15 and VAL[0] == ("ctrl_1337_val", 245, 94, 86)
    assert all(tp + fn == 331 for _, tp, _, fn in VAL)            # validation gold positives


def test_per_model_f1_equals_the_saved_column():
    saved = {l.split()[0]: l.split()[4] for l in read_text(NUMBERS, "bootstrap_output.txt").splitlines()[2:18]}
    for model, tp, fp, fn in BOOT["rows"]:
        assert "%.4f" % rt.prf(tp, fp, fn)[2] == saved[model], model


def test_arm_means_equal_the_saved_bootstrap_report():
    arms = rt.arm_summary(BOOT["rows"])
    for metric in ("F1", "P", "R"):
        for arm in ("control", "A", "B", "released"):
            assert rt.fmt(arms[arm][metric]) == BOOT["arms"][metric][arm][0], (metric, arm)
    assert [rt.fmt(arms[a]["F1"]) for a in ("control", "A", "B")] == ["0.6607", "0.6504", "0.6531"]


def test_seed_standard_deviations_of_the_paper():
    arms = rt.arm_summary(BOOT["rows"])
    assert "%.3f" % arms["control"]["F1_sd"] == "0.017" and "%.3f" % arms["A"]["F1_sd"] == "0.023"
    assert arms["released"]["F1_sd"] is None and arms["released"]["n"] == 1


def test_validation_means_and_standard_deviations():
    arms = rt.arm_summary(VAL)
    assert (rt.fmt(arms["control"]["F1"]), rt.fmt(arms["control"]["F1_sd"])) == ("0.6974", "0.0342")
    assert (rt.fmt(arms["A"]["F1"]), rt.fmt(arms["A"]["F1_sd"])) == ("0.6888", "0.0221")
    assert (rt.fmt(arms["B"]["F1"]), rt.fmt(arms["B"]["F1_sd"])) == ("0.6992", "0.0072")
    assert "released" not in arms                                 # the released model has no saved validation block


def test_validation_f1_from_counts_equals_etudes_own_column():
    for line in read_text(NUMBERS, "etude_recount_val.txt").splitlines():
        if line.startswith("exact\tPivot\tMedication\t"):
            f = line.split("\t")
            assert abs(rt.prf(int(float(f[5])), int(float(f[6])), int(float(f[8])))[2] - float(f[11])) < 1e-12


def test_table_text_and_command(tmp_path):
    table = rt.results_table(BOOT, VAL)
    lines = table.splitlines()
    assert len(lines) == 2 + 2 + 16 + 1 + 2 + 4
    assert "| ctrl_1337 | control | 170 | 98 | 69 | 0.6343 | 0.7113 | 0.6706 | 0.7313 |" in lines
    assert "| clip_test_dnote | released | 166 | 93 | 73 | 0.6409 | 0.6946 | 0.6667 |  |" in lines
    control = [l for l in lines if l.startswith("| control | 5 |")]
    assert len(control) == 1 and control[0].startswith("| control | 5 | 0.6456 | 0.6770 | 0.6607 | 0.01")
    assert control[0].endswith("| [0.5926, 0.7200] | 0.6974 | 0.0342 |")
    assert lines[-1].startswith("| released | 1 | 0.6409 | 0.6946 | 0.6667 |  | [0.6032, 0.7218] |")
    out = str(tmp_path / "table.md")
    res = run_new("report", "results-table", "--bootstrap", NUMBERS + "/bootstrap_output.txt",
                  "--val-recount", NUMBERS + "/etude_recount_val.txt", "--out", out)
    assert res.returncode == 0, res.stderr.decode()
    assert res.stdout.decode() == table + "\n" == open(out, encoding="utf-8").read()


def test_arm_names_agree_with_the_bootstrap_module():
    import pytest
    pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    from clipmed.stats import bootstrap as sb
    for arm, names in sb.ARMS.items():
        assert all(rt.arm_of(n) == arm for n in names)
    assert rt.arm_of(sb.RELEASED) == "released"
