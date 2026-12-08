"""Tests for the supplement tables."""

import pandas as pd
import pytest

from mi_latency import stats
from mi_latency.scripts import supplement_numbers as sup
from mi_latency.scripts.paper_numbers import Numbers

WINDOWS = [{"s": 0.5, "macro": "Half"}, {"s": 3.0, "macro": "Three"}]
CONFIG = {
    "decoders": {"tangent_space": {"macro": "TS", "label": "TS"}, "eegnet": {"macro": "EEGNet", "label": "EEGNet"}},
    "windows": WINDOWS,
    "supplement": {"procedure_table": {"deep_decoders": ["eegnet"], "reference_decoders": ["tangent_space"],
                                       "bug_decoders": ["eegnet"]}},
}


def scores(decoders=("tangent_space", "eegnet"), subjects=(1, 2), seeds=(0,), kappa=0.5, clean_shift=0.1):
    return pd.DataFrame([{stats.SUBJECT: s, stats.DECODER: d, stats.WINDOW: w["s"], "seed": k,
                          "kappa": kappa + 0.1 * s + 0.01 * k, "artifact_free_kappa": kappa + 0.1 * s + clean_shift}
                         for s in subjects for d in decoders for w in WINDOWS for k in seeds])


def test_per_subject_rows_print_every_subject_in_order():
    values = stats.subject_means(scores(subjects=(2, 1)), "kappa")
    rows = sup.per_subject_rows(values, CONFIG, 2)
    assert rows[0] == r"TS & 0.5 & 0.60 & 0.70 \\"
    assert r"\midrule" in rows and len(rows) == 2 * len(WINDOWS) + 1


def test_per_subject_rows_refuse_a_missing_subject():
    values = stats.subject_means(scores(), "kappa")
    values = values[~((values[stats.SUBJECT] == 2) & (values[stats.DECODER] == "eegnet"))]
    with pytest.raises(ValueError, match="lacks subjects"):
        sup.per_subject_rows(values, CONFIG, 2)


def test_artifact_free_difference_uses_seed_means():
    values = sup.artifact_free_values(scores(seeds=(0, 1)))
    # all-trial seed mean = base + 0.005, artifact-free = base + 0.1
    assert values["difference"].round(6).eq(0.095).all()


def test_difference_rows_skip_decoders_a_block_lacks():
    block = sup.artifact_free_values(scores(decoders=("eegnet",)))
    rows = sup.difference_rows({"2a": block}, CONFIG, 3)
    assert rows == [r"2a & EEGNet & 0.100 & 0.100 \\"]


def test_cell_mean_refuses_an_empty_cell():
    with pytest.raises(ValueError, match="no kappa values"):
        sup.cell_mean(scores(), "shallow", 0.5, "kappa")


def test_one_refuses_zero_and_two_rows():
    table = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="found 2"):
        sup.one(table, "two rows")
    with pytest.raises(ValueError, match="found 0"):
        sup.one(table.iloc[:0], "no rows")


def summary_rows():
    rows = []
    for procedure, decoders in (("primary", ("tangent_space", "eegnet")), ("fixed epochs (post hoc)", ("eegnet",))):
        for d in decoders:
            for w in WINDOWS:
                rows.append({"procedure": procedure, "metric": "kappa", stats.DECODER: d, stats.WINDOW: w["s"],
                             "mean": 0.4 if procedure == "primary" else 0.5})
    return pd.DataFrame(rows)


LABELS = {"procedures": {"reported": "primary", "post_hoc": "fixed epochs (post hoc)"},
          "rows": {"primary": "reported", "fixed epochs (post hoc)": "post hoc", "bug": "bug"}}


def test_procedure_rows_order_and_reference():
    bug = stats.subject_means(scores(decoders=("eegnet",), kappa=0.0), "kappa")
    rows = sup.procedure_rows(summary_rows(), bug, CONFIG, LABELS, 2)
    assert rows == [r"EEGNet & reported & 0.40 & 0.40 \\", r"EEGNet & post hoc & 0.50 & 0.50 \\",
                    r"EEGNet & bug & 0.15 & 0.15 \\", r"\midrule", r"TS & reported & 0.40 & 0.40 \\"]


def test_procedure_rows_refuse_a_missing_post_hoc_row():
    summary = summary_rows()
    summary = summary[~((summary["procedure"] == "fixed epochs (post hoc)") & (summary[stats.WINDOW] == 3.0))]
    with pytest.raises(ValueError, match="fixed epochs"):
        sup.procedure_rows(summary, scores(), CONFIG, LABELS, 2)


def wilcoxon():
    return pd.DataFrame({"decoder_a": ["tangent_space", "eegnet", "csp_lda"],
                         "decoder_b": ["eegnet", "csp_lda", "tangent_space"],
                         "reject": [True, True, False], "git_commit": ["abc"] * 3})


def test_rejection_macros_count_the_pair_in_either_order():
    numbers = Numbers()
    sup.rejection_macros(numbers, wilcoxon(), "w.csv", "Run", ["eegnet", "tangent_space"])
    values = {r["macro"]: r["value"] for r in numbers.rows}
    assert values == {"supRunRejections": "2", "supRunTests": "3", "supRunPairRejections": "1"}


def test_rejection_macros_refuse_an_unknown_pair():
    with pytest.raises(ValueError, match="no rows for the pair"):
        sup.rejection_macros(Numbers(), wilcoxon(), "w.csv", "Run", ["shallow", "eegnet"])


NIGHT_SETTINGS = {"ac_columns": ["consumer_on_ac_power", "outlet_on_ac_power"],
                  "perf_column": "consumer_cpu_perf_pinned_pct", "perf_decimals": 0}


def night(subjects, off_ac_rows=0, backlog=0):
    n = len(subjects)
    return pd.DataFrame({stats.SUBJECT: subjects, "consumer_on_ac_power": [i >= off_ac_rows for i in range(n)],
                         "outlet_on_ac_power": [True] * n, "consumer_cpu_perf_pinned_pct": [100.0 - i for i in range(n)],
                         "n_backlog": [backlog] * n, "labels_equal_fast": [True] * n})


def test_night_rows_mark_used_subjects_power_and_backlog():
    rows = sup.night_rows({1: night([1, 2], off_ac_rows=1, backlog=3), 2: night([2])}, {1: 1, 2: 2}, NIGHT_SETTINGS)
    assert rows == [r"1 & 1, 2 & 1 & 99 & 1 & 6 & 2 / 2 \\", r"2 & 2 & 2 & 100 & 0 & 0 & 1 / 1 \\"]


@pytest.mark.parametrize("subjects, text", [([], "--"), ([3], "3"), ([1, 2], "1, 2"), ([5, 1, 2, 3, 4], "1--5"),
                                            ([5, 8, 9], "5, 8, 9"), ([1, 2, 3, 7, 8, 9, 9], "1--3, 7--9")])
def test_subject_ranges(subjects, text):
    assert sup.subject_ranges(subjects) == text


def test_night_rows_print_a_dash_when_no_subject_is_used():
    rows = sup.night_rows({1: night([1])}, {1: 2}, NIGHT_SETTINGS)
    assert " & -- & " in rows[0]


def pacing():
    return pd.DataFrame([{stats.DECODER: "eegnet", stats.WINDOW: 0.5, "condition": c, "p50_ms": v}
                         for c, v in (("back_to_back", 0.5), ("sleep", 1.0))])


def test_pacing_rows_follow_the_condition_order():
    assert sup.pacing_rows(pacing(), CONFIG, ["sleep", "back_to_back"], "p50_ms", 2) == [r"EEGNet & 0.5 & 1.00 & 0.50 \\"]


def test_pacing_rows_refuse_a_missing_condition_and_an_empty_table():
    with pytest.raises(ValueError, match="spin"):
        sup.pacing_rows(pacing(), CONFIG, ["spin"], "p50_ms", 2)
    with pytest.raises(ValueError, match="no rows"):
        sup.pacing_rows(pacing().assign(**{stats.DECODER: "shallow"}), CONFIG, ["sleep"], "p50_ms", 2)


def test_regression_values_pair_the_same_cells():
    main = scores(decoders=("eegnet",))
    corrected = main.assign(kappa=main["kappa"] + 0.02)
    values = sup.regression_values(main, corrected.iloc[::-1])
    assert values["difference"].round(6).eq(0.02).all() and len(values) == len(main)


def test_regression_values_refuse_disjoint_runs():
    with pytest.raises(ValueError, match="share no cells"):
        sup.regression_values(scores(decoders=("eegnet",)), scores(decoders=("tangent_space",)))


def itr_scores(swap_at=None, best_shift=False):
    rows = []
    for d, base in (("tangent_space", 0.6), ("eegnet", 0.4)):
        for w in WINDOWS:
            kappa = base if w["s"] != swap_at else 1.0 - base
            itr = 10.0 / w["s"] if not (best_shift and d == "eegnet") else w["s"]
            rows.append({stats.SUBJECT: 1, stats.DECODER: d, stats.WINDOW: w["s"], "kappa": kappa,
                         "itr_bits_per_min": itr})
    return pd.DataFrame(rows)


def test_rankings_kept_counts_windows_and_decoders():
    assert sup.rankings_kept(itr_scores(), itr_scores()) == (2, 2)
    assert sup.rankings_kept(itr_scores(), itr_scores(swap_at=3.0)) == (1, 2)
    assert sup.rankings_kept(itr_scores(), itr_scores(best_shift=True)) == (2, 1)


def test_rankings_kept_refuse_different_decoders():
    with pytest.raises(ValueError, match="different decoders"):
        sup.rankings_kept(itr_scores(), itr_scores().query("decoder == 'eegnet'"))


def test_seed_spread_needs_two_seeds():
    spread = sup.seed_spread(scores(decoders=("eegnet",), seeds=(0, 1)))
    assert spread["difference"].round(6).gt(0).all()
    with pytest.raises(ValueError, match="two seeds"):
        sup.seed_spread(scores(decoders=("eegnet",), seeds=(0,)))
