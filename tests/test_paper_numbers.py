"""Tests for the paper-numbers script."""

import copy
import re

import pandas as pd
import pytest
import yaml

from mi_latency import stats
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import paper_numbers as pn

CONFIG = load_config(REPO_ROOT / "configs" / "paper.yaml")
DECODERS = list(CONFIG["decoders"])
WINDOWS = [w["s"] for w in CONFIG["windows"]]
COMMIT = "abc123"


def test_config_names_both_datasets_and_the_d2_grid():
    assert [d["macro"] for d in CONFIG["datasets"].values()] == ["A", "B"]
    assert WINDOWS == [0.5, 1.0, 1.5, 2.0, 3.0]
    assert set(DECODERS) == {"csp_lda", "tangent_space", "eegnet", "shallow"}
    assert "budget" in CONFIG["datasets"]["bci_iv_2a"] and "budget" not in CONFIG["datasets"]["bci_iv_2b"]
    assert CONFIG["latency"]["primary_thread_setting"] in CONFIG["latency"]["thread_settings"]


def test_protocol_window_grid_is_the_same_on_both_datasets():
    # winMin / winMax are read from the 2a config and printed for both datasets
    grids = [load_config(REPO_ROOT / "configs" / name)["windows"]["lengths_s"]
             for name in ("classical_2a.yaml", "deep_2a.yaml", "classical_2b.yaml", "deep_2b.yaml")]
    assert all(grid == WINDOWS for grid in grids)


# --- protocol constants -----------------------------------------------------------------------------------------


def test_config_lookup_follows_a_dotted_path_and_names_the_missing_part():
    config = {"windows": {"lengths_s": [0.5, 3.0]}, "flat": 1}
    assert pn.config_lookup(config, "windows.lengths_s") == [0.5, 3.0]
    assert pn.config_lookup(config, "flat") == 1
    with pytest.raises(KeyError, match="'offset_s' not found"):
        pn.config_lookup(config, "windows.offset_s")
    with pytest.raises(KeyError, match="'deeper' not found"):
        pn.config_lookup(config, "flat.deeper")          # a scalar has no children


@pytest.mark.parametrize("value, entry, text", [
    ([0.5, 1.0, 3.0], {"reduce": "min"}, "0.5"),
    ([0.5, 1.0, 3.0], {"reduce": "max"}, "3"),            # shortest form: 3.0 -> "3"
    (0.05, {"scale": 100}, "5"),                          # float noise of 0.05 * 100 does not print
    (10, {}, "10"),
    (1.0, {"decimals": 1}, "1.0"),
    ([0, 1, 2], {"reduce": "count"}, "3"),                # number of seeds
    ([1500, 2000], {"index": 0, "scale": 0.001}, "1.5"),  # ms printed in s
    (1.0e-12, {}, "1e-12"),                               # siunitx \num reads the exponent form
])
def test_protocol_text_reduces_scales_and_formats(value, entry, text):
    assert pn.protocol_text(value, entry) == text


def test_protocol_text_refuses_a_list_without_reduce_and_an_unknown_reduce():
    with pytest.raises(ValueError, match="needs a reduce"):
        pn.protocol_text([0.5, 3.0], {})
    with pytest.raises(ValueError, match="not one of"):
        pn.protocol_text([0.5, 3.0], {"reduce": "median"})


@pytest.mark.parametrize("index, text", [(0, "0.5"), (2, "1.5"), (4, "3")])   # first, middle, last
def test_protocol_text_picks_one_list_element_by_index(index, text):
    assert pn.protocol_text([0.5, 1.0, 1.5, 2.0, 3.0], {"index": index}) == text


@pytest.mark.parametrize("value, entry, message", [
    ([0.5, 3.0], {"index": 2}, "not a position"),          # one past the end
    ([0.5, 3.0], {"index": -1}, "not a position"),         # no counting from the end: the grid order is explicit
    ([0.5, 3.0], {"index": True}, "not a position"),       # a YAML boolean is not an index
    ([0.5, 3.0], {"index": 1.0}, "not a position"),
    (2.0, {"index": 0}, "needs a list"),
    ([0.5, 3.0], {"index": 0, "reduce": "min"}, "not both"),
])
def test_protocol_text_refuses_a_bad_index(value, entry, message):
    with pytest.raises(ValueError, match=message):
        pn.protocol_text(value, entry)


def test_realtime_macros_refuse_an_empty_night_list(tmp_path):
    with pytest.raises(ValueError, match="realtime_nights is empty"):
        pn.realtime_macros(pn.Numbers(), {"macro": "A", "realtime_stages": "x{night}.csv", "realtime_nights": []}, 0)


def eog_dataset(tmp_path):
    root = tmp_path / "eog"
    root.mkdir()
    eog_files(root)
    r = str(root)
    return {"macro": "A", "eog_check": f"{r}/eog_check.csv", "eog_permutation_null": f"{r}/eog_null.csv",
            "eog_alpha_config": f"{r}/alpha.yaml", "eog_regression": f"{r}/eog_regression.csv"}


def test_eog_macros_refuse_a_missing_source_or_regression_band(tmp_path):
    dataset = eog_dataset(tmp_path)
    config = copy.deepcopy(CONFIG)
    config["eog"]["sources"] = {"eog_vertical": "Vertical"}
    with pytest.raises(ValueError, match="no rows of source 'eog_vertical'"):
        pn.eog_macros(pn.Numbers(), dataset, 0, config)
    config = copy.deepcopy(CONFIG)
    config["eog"]["regression_band"] = "low"
    with pytest.raises(ValueError, match="no rows of band 'low'"):
        pn.eog_macros(pn.Numbers(), dataset, 0, config)


def test_eog_null_agreement_follows_the_alpha_of_the_named_config(tmp_path):
    dataset = eog_dataset(tmp_path)
    (tmp_path / "eog" / "alpha.yaml").write_text("evaluation:\n  chance_alpha: 0.1\n", encoding="utf-8")
    numbers = pn.Numbers()
    pn.eog_macros(numbers, dataset, 0, CONFIG)
    values = {r["macro"]: r["value"] for r in numbers.rows}
    # at alpha 0.1 the p = 0.07 row (above the threshold) now agrees too: 4 of 5, against 3 of 5 at 0.05
    assert values["eogNullAgreeA"] == "4" and values["eogNullCellsA"] == "5"


def test_protocol_macros_read_the_named_config_with_file_and_key_as_source(tmp_path):
    cfg = tmp_path / "proto.yaml"
    cfg.write_text("windows:\n  lengths_s: [0.5, 2.0, 3.0]\n", encoding="utf-8")
    numbers = pn.Numbers()
    pn.protocol_macros(numbers, {"winMax": {"config": str(cfg), "key": "windows.lengths_s", "reduce": "max"}}, COMMIT)
    assert numbers.rows == [{"macro": "winMax", "value": "3", "source": f"{cfg}:windows.lengths_s",
                             "source_commit": COMMIT}]
    with pytest.raises(ValueError, match="letters only"):
        pn.protocol_macros(pn.Numbers(), {"win1": {"config": str(cfg), "key": "windows.lengths_s",
                                                   "reduce": "min"}}, COMMIT)


def test_methods_macros_printed_once_hold_for_both_deep_models_and_both_datasets():
    # III.C prints one batch size and one thread count for both deep models, and the 2a recipes for 2b
    a = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")["decoders"]
    b = load_config(REPO_ROOT / "configs" / "deep_2b.yaml")["decoders"]
    for key in ("batch_size", "n_threads"):
        assert a["eegnet"][key] == a["shallow"][key]
    recipe = ("model_params", "optimizer", "optimizer_params", "lr_scheduler", "batch_size", "max_epochs",
              "patience", "validation_runs", "input_scale", "n_threads")
    for model in ("eegnet", "shallow"):
        assert {k: a[model][k] for k in recipe} == {k: b[model][k] for k in recipe}
    seeds = [load_config(REPO_ROOT / "configs" / name)["offline"]["seeds"] for name in ("deep_2a.yaml", "deep_2b.yaml")]
    assert seeds[0] == seeds[1]
    c1, c5 = (load_config(REPO_ROOT / "configs" / name) for name in ("classical_2a.yaml", "classical_2b.yaml"))
    assert c1["preprocessing"] == c5["preprocessing"] and c1["windows"]["offset_s"] == c5["windows"]["offset_s"]
    assert c1["decoders"]["tangent_space"]["lr_C"] == c5["decoders"]["tangent_space"]["lr_C"]


def sysinfo_files(tmp_path, second_torch="2.14.1"):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame({"pkg_torch": ["2.14.1", "2.14.1"], "pkg_scipy": ["1.10", "1.10"], "ram_total_gib": [31.2, 31.2],
                  "os": ["Win_11", "Win_11"], "git_commit": ["c1", "c1"]}).to_csv(a, index=False)
    pd.DataFrame({"pkg_torch": [second_torch], "pkg_scipy": ["1.10"], "ram_total_gib": [31.2], "os": ["Win_11"],
                  "git_commit": ["c2"]}).to_csv(b, index=False)
    return {"both": [str(a), str(b)], "first": [str(a)]}


def test_sysinfo_macros_print_one_value_over_all_files_as_text(tmp_path):
    numbers = pn.Numbers()
    pn.sysinfo_macros(numbers, sysinfo_files(tmp_path), {
        "torchVersion": {"source": "both", "column": "pkg_torch"},
        "scipyVersion": {"source": "both", "column": "pkg_scipy"},      # read as text: "1.10", not 1.1
        "ramGib": {"source": "first", "column": "ram_total_gib", "decimals": 0},
    }, seed=0)
    rows = {r["macro"]: r for r in numbers.rows}
    assert rows["torchVersion"]["value"] == "2.14.1" and rows["scipyVersion"]["value"] == "1.10"
    assert rows["ramGib"]["value"] == "31"
    assert rows["torchVersion"]["source"].count(":pkg_torch") == 2           # both files named
    assert rows["torchVersion"]["source_commit"] == "c1+c2"


@pytest.mark.parametrize("entry, message", [
    ({"source": "both", "column": "pkg_numpy"}, "no column 'pkg_numpy'"),
    ({"source": "nowhere", "column": "pkg_torch"}, "unknown source"),
    ({"source": "first", "column": "os"}, "LaTeX special character"),       # "_" would break the macro
])
def test_sysinfo_macros_refuse_a_missing_column_source_or_special_character(tmp_path, entry, message):
    with pytest.raises(ValueError, match=message):
        pn.sysinfo_macros(pn.Numbers(), sysinfo_files(tmp_path), {"x": entry}, seed=0)


def test_sysinfo_macros_refuse_two_values_across_files(tmp_path):
    with pytest.raises(ValueError, match="holds 2 values"):
        pn.sysinfo_macros(pn.Numbers(), sysinfo_files(tmp_path, second_torch="2.15.0"),
                          {"torchVersion": {"source": "both", "column": "pkg_torch"}}, seed=0)


def test_dataset_count_macros_sum_sessions_per_subject_and_mark_totals(tmp_path):
    # 2b-like: three training sessions (120, 120, 160) and two test sessions (160, 160); subject 2 has a 40-trial
    # longer training session, subject 3 a 40-trial shorter test set
    table = facts_table([1, 2, 3], {"train": [120, 120, 160], "test": [160, 160]}, artifacts=3,
                        extra=[(2, "train", 40), (3, "test", -40)])
    table.to_csv(tmp_path / "facts.csv", index=False)
    numbers = pn.Numbers()
    pn.dataset_count_macros(numbers, {"dataset_facts": str(tmp_path / "facts.csv"), "macro": "B"}, seed=0)
    m = {r["macro"]: r["value"] for r in numbers.rows}
    assert m == {"trainTrialsMinB": "400", "trainTrialsMaxB": "440", "trialsTrainB": "1240", "artifactTrainB": "27",
                 "testTrialsMinB": "280", "testTrialsMaxB": "320", "trialsTestB": "920", "artifactTestB": "18"}
    assert {r["source_commit"] for r in numbers.rows} == {COMMIT}


def test_dataset_count_macros_refuse_a_missing_split(tmp_path):
    facts_table([1, 2], {"train": [288]}).to_csv(tmp_path / "facts.csv", index=False)
    with pytest.raises(ValueError, match="no rows with split 'test'"):
        pn.dataset_count_macros(pn.Numbers(), {"dataset_facts": str(tmp_path / "facts.csv"), "macro": "A"}, seed=0)


def test_paper_config_reads_each_datasets_own_facts_and_cue():
    assert CONFIG["datasets"]["bci_iv_2a"]["dataset_facts"] == "results/sanity_2a/dataset_facts.csv"
    assert CONFIG["datasets"]["bci_iv_2b"]["dataset_facts"] == "results/dataset_2b/dataset_facts.csv"
    assert CONFIG["protocol"]["cueA"]["config"] == "configs/classical_2a.yaml"
    assert CONFIG["protocol"]["cueB"]["config"] == "configs/classical_2b.yaml"


def test_primary_thread_must_be_a_configured_setting():
    assert pn.primary_thread(CONFIG["latency"]) == "single"
    with pytest.raises(ValueError, match="not among"):
        pn.primary_thread({"primary_thread_setting": "quad", "thread_settings": {"single": {}}})


# --- formatting and names --------------------------------------------------------------------------------------


@pytest.mark.parametrize("value, decimals, text", [(0.5678, 2, "0.57"), (-0.0004, 3, "0.000"), (2, 0, "2"),
                                                   (-0.0345, 2, "-0.03"), (124.62, 0, "125")])
def test_fmt_fixed_decimals_without_negative_zero(value, decimals, text):
    assert pn.fmt(value, decimals) == text


@pytest.mark.parametrize("p, text", [(0.0233, "0.023"), (0.0009, "<0.001"), (0.001, "0.001"), (1.0, "1.000")])
def test_fmt_p_floors_at_the_printable_precision(p, text):
    assert pn.fmt_p(p, 3) == text


def test_macro_names_are_letters_only():
    assert pn.macro_name("kappa", "A", "TS", "Two") == "kappaATSTwo"
    with pytest.raises(ValueError, match="letters only"):
        pn.macro_name("kappa", "2a")
    with pytest.raises(ValueError, match="letters only"):
        pn.macro_name("lat", "p50")


def test_numbers_refuse_a_duplicate_and_write_source_comments():
    numbers = pn.Numbers()
    numbers.add("kappaATSTwo", "0.568", "results/x.csv", COMMIT)
    with pytest.raises(ValueError, match="defined twice"):
        numbers.add("kappaATSTwo", "0.5", "results/x.csv", COMMIT)
    tex = numbers.tex("header")
    assert tex.splitlines()[0] == "% header"
    assert "\\newcommand{\\kappaATSTwo}{0.568} % source: results/x.csv @ abc123" in tex


def test_source_commit_joins_distinct_commits():
    assert pn.source_commit(pd.DataFrame({"git_commit": ["b", "a", "b"]})) == "a+b"
    assert pn.source_commit(pd.DataFrame({"x": [1]})) == "unknown"


# --- hypothesis readings ----------------------------------------------------------------------------------------


def page(rejects):
    return pd.DataFrame({stats.DECODER: DECODERS, "reject": rejects, "p_holm": [0.01] * 4})


def test_h1_supported_only_when_every_decoder_rejects():
    assert pn.h1_reading(page([True] * 4)) == (pn.SUPPORTED, "Page (Holm) rejects for 4 of 4 decoders")
    assert pn.h1_reading(page([True, True, False, True]))[0] == pn.REJECTED


def wilcoxon(diffs, rejects, a="csp_lda", b="tangent_space"):
    return pd.DataFrame({"decoder_a": a, "decoder_b": b, "mean_diff": diffs, "reject": rejects, stats.WINDOW: WINDOWS})


def h2(within, equivalent):
    return pd.DataFrame({stats.WINDOW: [0.5, 1.0], "within_margin": within, "equivalent": equivalent})


LABELS = {name: d["label"] for name, d in CONFIG["decoders"].items()}
PAIR = ["tangent_space", "csp_lda"]


def test_h2_reading_flips_the_sign_of_a_reversed_pair_and_counts_holm():
    # stored as csp_lda - tangent_space: negative means tangent space is higher
    verdict, text = pn.h2_reading(wilcoxon([-0.01, -0.02, -0.03, -0.08, -0.08], [False, False, False, True, True]),
                                  h2([True, True], [False, False]), PAIR, LABELS)
    assert verdict == pn.SUPPORTED
    assert text.startswith("Tangent space + LR above CSP + LDA at 5 of 5 windows (2 after Holm)")
    assert "within the margin at 2 of 2 windows, equivalent at 0" in text


def test_h2_reading_is_mixed_when_one_part_fails_and_rejected_when_both_fail_everywhere():
    mixed, _ = pn.h2_reading(wilcoxon([0.01, -0.02, -0.03, -0.08, -0.08], [False] * 5), h2([True, True], [True, True]),
                             PAIR, LABELS)
    assert mixed == pn.MIXED
    rejected, _ = pn.h2_reading(wilcoxon([0.01, 0.02, 0.03, 0.08, 0.08], [True] * 5), h2([False, False], [False, False]),
                                PAIR, LABELS)
    assert rejected == pn.REJECTED
    with pytest.raises(ValueError, match="no Wilcoxon rows"):
        pn.h2_reading(wilcoxon([0.0] * 5, [False] * 5, a="eegnet", b="shallow"), h2([True, True], [True, True]), PAIR, LABELS)


def verdict_table():
    return pd.DataFrame([{"thread_setting": "single", "part": "H3a", "holds_launch1": False, "holds_launch2": False,
                          "outcome": "not supported"},
                         {"thread_setting": "single", "part": "H3b", "holds_launch1": True, "holds_launch2": True,
                          "outcome": "supported"},
                         {"thread_setting": "multi", "part": "H3a", "holds_launch1": True, "holds_launch2": False,
                          "outcome": "not supported"}])


def test_h3_reading_takes_the_recorded_outcome_of_the_named_thread_setting():
    assert pn.h3_reading(verdict_table(), "H3a", "single") == (pn.REJECTED, "holds in 0 of 2 launches")
    assert pn.h3_reading(verdict_table(), "H3b", "single") == (pn.SUPPORTED, "holds in 2 of 2 launches")
    assert pn.h3_reading(verdict_table(), "H3a", "multi")[1].endswith("holds in 1 of 2 launches")
    with pytest.raises(ValueError, match="expected one H3b"):
        pn.h3_reading(verdict_table(), "H3b", "multi")


def h4(best):
    return pd.DataFrame({stats.DECODER: DECODERS, "best_window_s": best, "best_mean": [30.0] * 4})


def test_h4_reading_counts_interior_best_windows():
    interior = CONFIG["statistics"]["h4_interior_windows_s"]
    assert pn.h4_reading(h4([0.5, 0.5, 0.5, 0.5]), interior) == (pn.REJECTED, "best mean ITR at 0.5, 0.5, 0.5, 0.5 s per decoder; 0 of 4 interior")
    assert pn.h4_reading(h4([1.0, 1.5, 2.0, 1.0]), interior)[0] == pn.SUPPORTED
    assert pn.h4_reading(h4([0.5, 1.0, 1.0, 0.5]), interior) == (pn.MIXED, "best mean ITR at 0.5, 1, 1, 0.5 s per decoder; 2 of 4 interior")
    assert pn.h4_reading(h4([3.0, 3.0, 3.0, 3.0]), interior)[0] == pn.REJECTED


def test_hypothesis_rows_one_per_hypothesis_with_a_placeholder_for_missing_datasets():
    readings = {"2a": {h: (pn.SUPPORTED, "x") for h in pn.HYPOTHESES}, "2b": {"H1": (pn.REJECTED, "y")}}
    rows = pn.hypothesis_rows(readings, ["2a", "2b"])
    assert len(rows) == len(pn.HYPOTHESES)
    assert rows[0] == r"H1 & supported (x) & rejected (y) \\"
    assert rows[1] == r"H2 & supported (x) & -- (not measured on this dataset) \\"


# --- the whole script on synthetic results ----------------------------------------------------------------------


def prov(n):
    return {"seed": [0] * n, "config": ["c"] * n, "git_commit": [COMMIT] * n, "git_dirty": [False] * n}


def facts_table(subjects, sessions, artifacts=2, extra=None):
    rows = [{"subject": s, "session": f"{i}{split}", "split": split, "n_trials": n, "n_artifact_trials": artifacts}
            for s in subjects for split, counts in sessions.items() for i, n in enumerate(counts)]
    rows += [{"subject": s, "session": f"x{split}", "split": split, "n_trials": n, "n_artifact_trials": 0}
             for s, split, n in (extra or [])]
    table = pd.DataFrame(rows)
    return table.assign(**prov(len(table)))


def fake_results(root, letter_offset=0.0):
    root.mkdir(parents=True)
    cells = [(d, w) for d in DECODERS for w in WINDOWS]
    summary = pd.DataFrame([{stats.DECODER: d, stats.WINDOW: w, "metric": metric, "n_subjects": 9,
                             "mean": base + 0.1 * w + letter_offset, "lower": base + 0.1 * w - 0.05 + letter_offset,
                             "upper": base + 0.1 * w + 0.05 + letter_offset, "procedure": "primary"}
                            for d, w in cells for metric, base in (("kappa", 0.3), ("itr_bits_per_min", 20.0))])
    summary = pd.concat([summary, summary.head(1).assign(procedure="fixed epochs (post hoc)", mean=9.0)], ignore_index=True)
    summary.assign(**prov(len(summary))).to_csv(root / "figure_summary.csv", index=False)

    def scores(decoders, seed):
        return pd.DataFrame([{stats.SUBJECT: s, stats.DECODER: d, stats.WINDOW: w, "accuracy": 0.5,
                              "kappa": 0.1 * s + 0.01 * seed + letter_offset, "itr_bits_per_min": 10.0 + s}
                             for s in range(1, 10) for d in decoders for w in WINDOWS])
    scores(["csp_lda", "tangent_space"], 0).assign(**prov(90)).to_csv(root / "classical.csv", index=False)
    for seed in (0, 1):
        scores(["eegnet", "shallow"], seed).assign(**prov(90)).to_csv(root / f"deep_{seed}.csv", index=False)

    (root / "stats").mkdir()
    pd.DataFrame({stats.DECODER: DECODERS, "metric": "kappa", "reject": [True] * 4,
                  "p_holm": [0.0004, 0.0004, 0.0011, 0.0004]}).assign(**prov(4)).to_csv(root / "stats" / "page.csv", index=False)
    pd.DataFrame({stats.WINDOW: WINDOWS, "metric": "kappa", "p": [0.0006, 0.0018, 0.0004, 0.00006, 0.0002]}
                 ).assign(**prov(5)).to_csv(root / "stats" / "friedman.csv", index=False)
    pairs = [(a, b) for i, a in enumerate(sorted(DECODERS)) for b in sorted(DECODERS)[i + 1:]]
    wil = pd.DataFrame([{"decoder_a": a, "decoder_b": b, "mean_diff": -0.05 if (a, b) == ("csp_lda", "tangent_space") else 0.02,
                         "reject": (a, b) == ("csp_lda", "tangent_space") and w >= 2.0, "p_holm": 0.023, stats.WINDOW: w,
                         "metric": "kappa", "method": "permutation" if (a, w) == ("eegnet", 0.5) else "exact",
                         "n_nonzero": 10 if (a, w) == ("eegnet", 0.5) else 9 if w == 1.0 else 8}
                        for w in WINDOWS for a, b in pairs])   # the floor reads the exact rows only (n = 9, not 10)
    wil.assign(**prov(len(wil))).to_csv(root / "stats" / "wilcoxon.csv", index=False)
    pd.DataFrame({stats.WINDOW: [0.5, 1.0], "difference": "eegnet - tangent_space", "metric": "accuracy",
                  "mean_diff": [-0.0309, -0.0431], "ci_lower": [-0.0629, -0.0730], "ci_upper": [0.0008, -0.0132],
                  "within_margin": [True, True], "equivalent": [False, False]}).assign(**prov(2)).to_csv(root / "stats" / "h2.csv", index=False)
    pd.DataFrame({stats.DECODER: DECODERS, "best_window_s": [0.5, 0.5, 1.0, 0.5], "best_mean": [36.75, 35.2, 28.4, 15.3],
                  "metric": "itr_bits_per_min"}).assign(**prov(4)).to_csv(root / "stats" / "h4.csv", index=False)

    lat = pd.DataFrame([{"thread_setting": t, "path": p, stats.DECODER: d, stats.WINDOW: w, "n_rows": 18,
                         "median_p50_ms": 0.1667 * (1 + i) * (2 if t == "multi" else 1), "max_p99_ms": 0.31 * (1 + i)}
                        for t in ("single", "multi") for p in ("decide", "wrapper") for i, d in enumerate(DECODERS) for w in WINDOWS])
    lat.assign(**prov(len(lat))).to_csv(root / "latency_window_summary_seed0.csv", index=False)
    h3a = pd.DataFrame([{"launch": l, "thread_setting": t, stats.DECODER: d, stats.WINDOW: w, "median_ratio": r}
                        for l in (1, 2) for t in ("single", "multi") for d, r in (("eegnet", 0.69), ("shallow", 2.36)) for w in WINDOWS])
    h3a.assign(**prov(len(h3a))).to_csv(root / "h3a_seed0.csv", index=False)
    h3b = pd.DataFrame([{"launch": l, "thread_setting": t, stats.DECODER: d, stats.WINDOW: w, "max_tail_ms": 1.89,
                         "min_window_over_tail": 353.4} for l in (1, 2) for t in ("single", "multi") for d in DECODERS for w in WINDOWS])
    h3b.assign(**prov(len(h3b))).to_csv(root / "h3b_seed0.csv", index=False)
    verdict = pd.DataFrame([{"thread_setting": t, "role": "x", "part": part, "holds_launch1": holds, "holds_launch2": holds,
                             "outcome": "supported" if holds else "not supported"}
                            for t in ("single", "multi") for part, holds in (("H3a", False), ("H3b", True),
                                                                              ("H3b (i) feasibility", True))])
    verdict.assign(**prov(len(verdict))).to_csv(root / "h3_verdict_seed0.csv", index=False)
    spread = pd.DataFrame([{stats.SUBJECT: 1, stats.DECODER: d, stats.WINDOW: w, "thread_setting": t, "path": p,
                            "p50_ms_spread": 0.2 if t == "single" and p == "decide" else 0.9, "p99_ms_spread": 0.86}
                           for t in ("single", "multi") for p in ("decide", "wrapper") for d in DECODERS for w in WINDOWS])
    spread.assign(**prov(len(spread))).to_csv(root / "launch_spread_seed0.csv", index=False)
    eq = pd.DataFrame({stats.DECODER: ["csp_lda"] * 4, stats.WINDOW: 0.5, "run": range(4), "all_equal": [True, True, True, False]})
    eq.assign(**prov(4)).to_csv(root / "fast_equivalence_seed0.csv", index=False)

    budget = pd.DataFrame([{stats.DECODER: d, stats.WINDOW: w, "filter_delay_min_ms": 31.98, "filter_delay_max_ms": 124.62,
                            "measured_p50_ms": 1.0, "measured_p99_ms": 2.47 if d == "csp_lda" else 2.0,
                            "inference_p50_ms": 0.57, "inference_p99_ms": 0.79,
                            "total_p99_ms": 4.1 if (d, w) == ("shallow", 3.0) else 2.2 if d == "csp_lda" else 3.1}
                           for d in DECODERS for w in WINDOWS])
    budget.assign(**prov(len(budget))).to_csv(root / "budget_seed0.csv", index=False)
    rule = pd.DataFrame([{stats.DECODER: d, stats.WINDOW: w, "n_subjects": 9, "n_subjects_dominated": 9,
                          "margin_min_ms": 372.5 if w == 0.5 else 800.0} for d in DECODERS for w in WINDOWS])
    rule.assign(**prov(len(rule))).to_csv(root / "budget_rule_seed0.csv", index=False)
    pd.DataFrame({stats.DECODER: ["csp_lda", "eegnet"], stats.WINDOW: 0.5, "launch": 1, "ratio_p50_min": [1.5, 2.0],
                  "ratio_p50_median": [3.3, 2.2], "ratio_p50_max": [3.4, 2.5]}).assign(**prov(2)).to_csv(root / "inference_consistency_summary_seed0.csv", index=False)

    pseudo_online_table(root)
    checkpoint_table(root)
    (root / "offset.yaml").write_text("windows:\n  offset_s: 0.5\n", encoding="utf-8")
    latency_cells(root)
    (root / "replay.yaml").write_text("realtime:\n  rows_from_night: {1: 2}\n", encoding="utf-8")
    facts_table(range(1, 10), {"train": [288], "test": [288]}).to_csv(root / "dataset_facts.csv", index=False)
    stages_tables(root)
    eog_files(root)

    r = str(root)
    return {"dataset_facts": f"{r}/dataset_facts.csv", "figure_summary": f"{r}/figure_summary.csv", "classical_results": f"{r}/classical.csv",
            "deep_results": f"{r}/deep_{{seed}}.csv", "deep_seeds": [0, 1], "stats_dir": f"{r}/stats",
            "latency_window_summary": f"{r}/latency_window_summary_seed{{seed}}.csv", "h3a": f"{r}/h3a_seed{{seed}}.csv",
            "h3b": f"{r}/h3b_seed{{seed}}.csv", "h3_verdict": f"{r}/h3_verdict_seed{{seed}}.csv",
            "launch_spread": f"{r}/launch_spread_seed{{seed}}.csv", "fast_equivalence": f"{r}/fast_equivalence_seed{{seed}}.csv",
            "budget": f"{r}/budget_seed{{seed}}.csv", "budget_rule": f"{r}/budget_rule_seed{{seed}}.csv",
            "inference_consistency": f"{r}/inference_consistency_summary_seed{{seed}}.csv",
            "realtime_stages": f"{r}/stages_seed{{seed}}_night{{night}}.csv", "realtime_nights": [1, 2],
            "realtime_stages_raw": f"{r}/stages_raw_seed{{seed}}_night{{night}}.csv.gz",
            "realtime_config": f"{r}/replay.yaml",
            "latency_cells": f"{r}/latency_seed{{seed}}_launch{{launch}}.csv", "latency_launches": [1, 2],
            "eog_check": f"{r}/eog_check.csv", "eog_permutation_null": f"{r}/eog_null.csv",
            "eog_alpha_config": f"{r}/alpha.yaml", "eog_regression": f"{r}/eog_regression.csv",
            "pseudo_online": f"{r}/pseudo_online_seed{{seed}}.csv", "checkpoint_summary": f"{r}/checkpoint_summary.csv",
            "window_offset": {"config": f"{r}/offset.yaml", "key": "windows.offset_s"}}


PO_BIN_S = 0.1


def pseudo_online_table(root):
    times = [k * PO_BIN_S for k in range(41)]                 # as run_replay writes the bins
    rows = [{stats.SUBJECT: subject, stats.DECODER: d, stats.WINDOW: w, "time_since_cue_s": t,
             "accuracy_mean": 0.99 if subject == 1 else 0.8 - 0.1 * abs(t - (0.5 + w))}
            for subject in (None, 1) for d in DECODERS for w in WINDOWS for t in times]
    table = pd.DataFrame(rows)
    table.assign(**prov(len(table))).to_csv(root / "pseudo_online_seed0.csv", index=False)


def checkpoint_table(root):
    rows = [{stats.DECODER: d, stats.WINDOW: w, "n_runs": 27, "kept_epoch_median": scale * (i + 1) * 20.0,
             "n_kept_epoch_le_10": 2 if d == "shallow" else 0, "n_collapsed": 1 if (d, w) == ("eegnet", 1.5) else 0,
             "mean_accuracy_kept_epoch_le_10": 0.30 + 0.02 * i if d == "shallow" else float("nan")}
            for d, scale in (("eegnet", 10), ("shallow", 1)) for i, w in enumerate(WINDOWS[:3])]
    table = pd.DataFrame(rows)
    table.assign(**prov(len(table))).to_csv(root / "checkpoint_summary.csv", index=False)


def latency_cells(root):
    for launch in (1, 2):
        rows = [{stats.SUBJECT: 1, "launch": launch, stats.DECODER: d, stats.WINDOW: w, "thread_setting": t, "path": p,
                 "p95_ms": (0.80 + 0.04 * launch if d == "shallow" else 0.3) * (2 if t == "multi" else 1) + (5.0 if p == "wrapper" else 0.0)}
                for t in ("single", "multi") for p in ("decide", "wrapper") for d in DECODERS for w in WINDOWS]
        table = pd.DataFrame(rows)
        table.assign(**prov(len(table))).to_csv(root / f"latency_seed0_launch{launch}.csv", index=False)


def stages_tables(root):
    night1 = pd.DataFrame({stats.SUBJECT: [1, 1], stats.DECODER: ["csp_lda", "eegnet"], stats.WINDOW: [0.5, 0.5],
                           "labels_equal_fast": [True, True], "dropped_samples": [0, 0], "run": [0, 0], "total_p95_ms": [9.0, 9.0],
                           "total_max_ms": [800.0, 900.0], "n_backlog": [26, 4], "n_decisions": [1000, 1000]})
    night2 = pd.DataFrame({stats.SUBJECT: [1], stats.DECODER: ["csp_lda"], stats.WINDOW: [0.5],
                           "labels_equal_fast": [False], "dropped_samples": [3], "run": [0], "total_p95_ms": [2.46],
                           "total_max_ms": [140.4], "n_backlog": [2], "n_decisions": [1200]})
    night1.assign(**prov(2)).to_csv(root / "stages_seed0_night1.csv", index=False)
    night2.assign(**prov(1)).to_csv(root / "stages_seed0_night2.csv", index=False)
    # Per decision: night 1 holds a 900 ms decision that the night selection must drop; night 2's worst decision is
    # 140.4 ms = 50 (pushed late) + 10 (transport) + 3 (processing) + 77.4 (command transport).
    stages_raw(1, [0.0], [0.9], [0.91], [0.92], [0.9], 1.0).to_csv(root / "stages_raw_seed0_night1.csv.gz", index=False)
    stages_raw(1, [0.0, 10.0], [0.001, 10.05], [0.002, 10.06], [0.003, 10.063], [0.004, 10.1404], 2.0).to_csv(
        root / "stages_raw_seed0_night2.csv.gz", index=False)


def stages_raw(subject, nominal, pushed, pulled, command_pushed, command_received, inference_ms):
    table = pd.DataFrame({"t_nominal": nominal, "t_pushed": pushed, "t_pulled": pulled,
                          "t_command_pushed": command_pushed, "t_command_received": command_received})
    table["total_ms"] = (table["t_command_received"] - table["t_nominal"]) * 1000.0
    table["inference_ms"] = inference_ms
    table.insert(0, stats.WINDOW, 0.5)
    table.insert(0, stats.DECODER, "csp_lda")
    table.insert(0, stats.SUBJECT, subject)
    return table.assign(**prov(len(table)))


def eog_files(root):
    rows = []
    for source, acc in (("eeg", 0.9), ("eog_decoding_band", 0.33), ("eog_low", 0.42)):
        for s in (1, 2, 3):
            for w in (0.5, 1.0):
                for d in ("csp_lda", "tangent_space"):
                    above = source != "eog_decoding_band" or s < 3 or (w == 1.0 and d == "csp_lda")
                    rows.append({stats.SUBJECT: s, stats.WINDOW: w, "source": source, stats.DECODER: d,
                                 "accuracy": acc + 0.01 * s + (0.06 if w == 1.0 else 0.0), "above_chance": above})
    check = pd.DataFrame(rows)
    check.assign(**prov(len(check))).to_csv(root / "eog_check.csv", index=False)
    null = pd.DataFrame({"accuracy": [0.40, 0.30, 0.31, 0.25, 0.29], "chance_threshold": [0.29] * 5,
                         "p_value": [0.005, 0.07, 0.04, 0.6, 0.03]})
    # agree: above & p<=a; above & p>a -> no; above & p<=a; below & p>a; at threshold (not above) & p<=a -> no
    null.assign(**prov(5)).to_csv(root / "eog_null.csv", index=False)
    (root / "alpha.yaml").write_text("evaluation:\n  chance_alpha: 0.05\n", encoding="utf-8")
    regression = pd.DataFrame({"band": ["decoding"] * 3 + ["recorded"] * 2,
                               "corr_before": [-0.30, 0.10, 0.20, -0.9, 0.9],
                               "corr_after": [-0.12, 0.05, 0.11, -0.1, 0.1]})
    regression.assign(**prov(5)).to_csv(root / "eog_regression.csv", index=False)


@pytest.fixture
def paper_config(tmp_path):
    config = copy.deepcopy(CONFIG)
    a = fake_results(tmp_path / "a")
    b = fake_results(tmp_path / "b", letter_offset=0.01)
    for key in ("budget", "budget_rule", "inference_consistency", "realtime_stages", "realtime_stages_raw",
                "realtime_nights", "realtime_config", "eog_regression"):
        del b[key]
    assert not {"realtime_stages", "eog_regression"} & set(config["datasets"]["bci_iv_2b"])   # 2a-only in the real config
    config["datasets"]["bci_iv_2a"] |= a
    config["datasets"]["bci_iv_2b"] |= b
    columns = {entry["column"] for entry in config["sysinfo"].values()}
    facts = pd.DataFrame({column: ["x"] for column in columns} | {"cpu_model": ["CPU 1"], "ram_total_gib": [31.2],
                                                                  "git_commit": [COMMIT]})
    facts.to_csv(tmp_path / "sysinfo.csv", index=False)
    config["sysinfo_sources"] = {name: [str(tmp_path / "sysinfo.csv")] for name in config["sysinfo_sources"]}
    config["outputs"] = {"numbers_tex": str(tmp_path / "out" / "numbers.tex"), "numbers_csv": str(tmp_path / "out" / "numbers.csv")}
    for name in ("kappa", "latency", "hypotheses"):
        config["tables"][name]["output"] = str(tmp_path / "out" / f"table_{name}.tex")
    return config


def write(tmp_path, config):
    path = tmp_path / "paper.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")   # keep the paper order of keys
    return str(path)


def macros(text):
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text))


def test_main_writes_macros_with_sources_tables_and_a_csv(tmp_path, paper_config):
    pn.main(["--config", write(tmp_path, paper_config), "--seed", "0"])
    tex = (tmp_path / "out" / "numbers.tex").read_text(encoding="utf-8")
    m = macros(tex)
    assert m["kappaATSTwo"] == "0.500" and m["kappaATSTwoLo"] == "0.450" and m["kappaATSTwoHi"] == "0.550"
    assert m["kappaBTSTwo"] == "0.510"                      # the second dataset's offset
    assert m["itrACSPHalf"] == "20.1"                       # ITR decimals from the config
    assert m["kappaAEEGNetHalfMin"] == "0.105" and m["kappaAEEGNetHalfMax"] == "0.905"   # subject means over two seeds
    assert m["nSubjectsA"] == "9"
    assert m["pageHolmAEEGNet"] == "0.001" and m["pageHolmATS"] == "<0.001" and m["pageRejectedA"] == "4"
    assert m["friedmanPATwo"] == "<0.001" and m["friedmanPAOne"] == "0.002"
    assert m["holmACSPTSTwo"] == "0.023" and m["diffACSPTSTwo"] == "-0.050"
    assert m["hTwoDiffAHalf"] == "-3.1" and m["hTwoDiffAOneLo"] == "-7.3"   # percentage points
    assert m["hTwoWithinA"] == "2" and m["hTwoEquivalentA"] == "0" and m["hTwoWindowsA"] == "2"
    assert m["hFourBestAEEGNet"] == "1" and m["hFourBestITRATS"] == "36.8"
    assert m["latATSHalf"] == "0.17" and m["latAMultiTSHalf"] == "0.33" and m["latTailAShallowThree"] == "1.24"
    assert m["hThreeARatioMinA"] == "0.69" and m["hThreeARatioMaxAMulti"] == "2.36"
    assert m["hThreeBTailMaxA"] == "1.89" and m["hThreeBWindowOverTailMinA"] == "353"
    assert m["hThreeBPNinetyFiveMaxA"] == "0.88" and m["hThreeBPNinetyFiveMaxAMulti"] == "1.76"   # primary path only
    assert m["hThreeBPNinetyFiveMaxB"] == "0.88"                                                  # 2b has no replay ...
    assert "budgetTotalPNinetyFiveMaxB" not in m                                                  # ... so no end-to-end p95
    assert m["budgetTotalPNinetyFiveMaxA"] == "2.5"           # the night the replay config names, not the superseded run
    assert m["budgetTotalTailMaxA"] == "4.1" and m["budgetTotalTailMinA"] == "2.2"
    # worst cases over the same rows: the superseded night-1 runs (800 / 900 ms, 30 late decisions) are not read
    assert (m["budgetTotalWorstA"], m["budgetBacklogA"], m["budgetBacklogRunsA"]) == ("140", "2", "1")
    assert (m["budgetDecisionsA"], m["budgetRunsA"]) == ("1200", "1") and "budgetTotalWorstB" not in m
    # pseudo-online: peak at offset + W, the last bin, the next window's peak time; subject rows ignored
    assert (m["poPeakATSHalf"], m["poPeakTimeATSHalf"], m["poEndATSHalf"], m["poEndTimeA"]) == ("0.80", "1", "0.50", "4")
    assert m["poAtNextPeakATSHalf"] == "0.75" and m["poPeakTimeATSOneHalf"] == "2" and "poAtNextPeakATSThree" not in m
    assert m["poPeakTimeBShallowThree"] == "3.5"
    # ITR from the cue (post hoc): 20.05 bit/min x 0.5 / (0.5 + 0.5); the best window moves to the longest one
    assert (m["itrCueATSHalf"], m["itrCueATSOne"], m["itrCueATSThree"]) == ("10.0", "13.4", "17.4")
    assert (m["itrCueBestATS"], m["itrCueInteriorA"], m["itrCueReadingA"]) == ("3", "0", "rejected")
    # deep training as it ran
    assert (m["ckptMedianMinAShallow"], m["ckptMedianMaxAShallow"], m["ckptEarlyAShallow"]) == ("20", "60", "6")
    assert (m["ckptRunsAEEGNet"], m["ckptCollapsedAEEGNet"], m["ckptMedianMaxAEEGNet"]) == ("81", "1", "600")
    assert m["ckptEarlyEpoch"] == "10"
    assert (m["ckptEarlyAccMinAShallow"], m["ckptEarlyAccMaxAShallow"]) == ("0.30", "0.34")
    assert "ckptEarlyAccMinAEEGNet" not in m                     # no early run, no mean
    assert (m["budgetWorstTotalA"], m["budgetWorstPushLateA"], m["budgetWorstTransportA"]) == ("140", "50", "10")
    assert (m["budgetWorstProcessingA"], m["budgetWorstCommandA"], m["budgetWorstInferenceA"]) == ("3.0", "77", "2.0")
    assert m["budgetInferenceMaxA"] == "2.0" and "budgetWorstTotalB" not in m
    # Wilcoxon floor: n = 9 from the exact rows (the permutation row's 10 is not read), six pairs per window
    assert (m["wilcoxonNA"], m["wilcoxonPairsA"], m["wilcoxonFloorA"], m["wilcoxonFloorHolmA"]) == ("9", "6", "0.0039", "0.023")
    assert m["hThreeAOutcomeA"] == "not supported" and m["hThreeBOutcomeA"] == "supported"
    assert m["spreadPFiftyMaxA"] == "20" and m["spreadPNinetyNineMaxA"] == "86"
    assert m["fastEquivalenceCellsA"] == "4" and m["fastEquivalenceEqualA"] == "3"
    assert m["filterDelayMinA"] == "32" and m["filterDelayMaxA"] == "125" and m["budgetMeasuredTailMaxA"] == "2.5"
    assert m["budgetCellsA"] == "180" and m["budgetCellsDominatedA"] == "180" and m["budgetMarginMinA"] == "372"
    assert m["inferenceRatioMinA"] == "1.50" and m["inferenceRatioMaxA"] == "3.40"
    assert m["inferenceRatioMedianMinA"] == "2.20" and m["inferenceRatioMedianMaxA"] == "3.30"
    assert "budgetCellsB" not in m                           # no budget on the second dataset
    # real-time runs: 3 runs over 2 nights, 2 distinct cells, one run with a label difference and 3 dropped samples
    assert (m["realtimeRunsA"], m["realtimeCellsA"], m["realtimeRunsEqualA"], m["realtimeDroppedA"]) == ("3", "2", "2", "3")
    assert "realtimeRunsB" not in m
    # EOG: subjects above threshold per window x decoder cell (EEG rows ignored), mean accuracy, null agreement
    assert (m["eogAboveMinABand"], m["eogAboveMaxABand"], m["eogAboveMinALow"], m["eogAboveMaxALow"]) == ("2", "3", "3", "3")
    assert (m["eogAccuracyMinABand"], m["eogAccuracyMaxABand"], m["eogAccuracyMaxALow"]) == ("0.35", "0.41", "0.50")
    assert (m["eogNullAgreeA"], m["eogNullCellsA"], m["eogNullAgreeB"]) == ("3", "5", "3")
    assert (m["eogCorrBeforeA"], m["eogCorrAfterA"]) == ("0.20", "0.11")   # |corr|, decoding band only
    assert "eogCorrBeforeB" not in m                         # no regression check on the second dataset
    # protocol constants from the repository's real protocol configs (configs/paper.yaml `protocol`)
    assert m["winMin"] == "0.5" and m["winMax"] == "3" and m["hTwoMaxWindow"] == "1"
    assert m["hTwoMarginPoints"] == "5" and m["hThreeAMinRatio"] == "10"
    assert m["cueA"] == "2" and m["cueB"] == "3" and m["imageryEndA"] == "6" and m["imageryEndB"] == "7"
    assert (m["winOne"], m["winOneHalf"], m["winTwo"]) == ("1", "1.5", "2")
    assert (m["hFourInteriorMin"], m["hFourInteriorMax"], m["stepMs"], m["hThreeBFactor"]) == ("1", "2", "100", "10")
    assert m["trainTrialsMinA"] == "288" and m["testTrialsMaxB"] == "288" and m["trialsTrainA"] == "2592"
    assert m["artifactTestA"] == "18"                        # 9 subjects x 2 marked trials in the fake facts
    assert m["cpuModel"] == "CPU 1" and m["ramGib"] == "31"   # machine and software from the results rows
    assert (m["nSeeds"], m["bandLow"], m["bandHigh"], m["lenientBandMin"]) == ("3", "8", "30", "1.5")
    protocol = set(paper_config["protocol"])
    assert all(f"@ {COMMIT}" in line for line in tex.splitlines()
               if line.startswith("\\newcommand") and line.split("}")[0][len("\\newcommand{\\"):] not in protocol)

    csv = pd.read_csv(tmp_path / "out" / "numbers.csv")
    assert len(csv) == len(m) and {"macro", "value", "source", "source_commit", "git_commit", "seed"} <= set(csv.columns)
    results_rows = ~csv["macro"].isin(protocol)
    assert (csv.loc[results_rows, "source_commit"] == COMMIT).all()
    proto_rows = csv[~results_rows]                          # read at the run's own commit, source = file:key
    assert (proto_rows["source_commit"] == proto_rows["git_commit"]).all()
    assert proto_rows.set_index("macro").loc["winMax", "source"] == "configs/classical_2a.yaml:windows.lengths_s"

    kappa = (tmp_path / "out" / "table_kappa.tex").read_text(encoding="utf-8").splitlines()
    body = [line for line in kappa if not line.startswith("%")]
    assert len(body) == 2 * 4 + 1 and body[4] == r"\midrule"
    assert body[0] == r"BCI IV 2a & Tangent space + LR & 0.350 [0.300, 0.400] & 0.500 [0.450, 0.550] & 0.100--0.900 \\"
    latency = [line for line in (tmp_path / "out" / "table_latency.tex").read_text(encoding="utf-8").splitlines()
               if not line.startswith("%")]
    assert latency[1] == r"CSP + LDA & 0.33 / 0.62 & 0.33 / 0.62 & 0.33 / 0.62 & 0.33 / 0.62 \\"   # decoder order of the config
    hyp = [line for line in (tmp_path / "out" / "table_hypotheses.tex").read_text(encoding="utf-8").splitlines()
           if not line.startswith("%")]
    assert [row.split(" & ")[0] for row in hyp] == list(pn.HYPOTHESES)
    assert hyp[0].startswith("H1 & supported (Page (Holm) rejects for 4 of 4 decoders) & supported")
    assert hyp[1].startswith("H2 & supported (Tangent space + LR above CSP + LDA at 5 of 5 windows (2 after Holm); within the margin at 2 of 2 windows, equivalent at 0)")
    assert hyp[2].startswith("H3a & rejected (holds in 0 of 2 launches)")
    assert hyp[4].startswith("H4 & mixed (best mean ITR at 0.5, 0.5, 1, 0.5 s per decoder; 1 of 4 interior)")


def test_main_refuses_a_missing_cell_instead_of_skipping_it(tmp_path, paper_config):
    path = paper_config["datasets"]["bci_iv_2a"]["figure_summary"]
    summary = pd.read_csv(path)
    summary[~((summary[stats.DECODER] == "shallow") & (summary[stats.WINDOW] == 3.0) & (summary["metric"] == "kappa"))
            ].to_csv(path, index=False)
    with pytest.raises(ValueError, match="expected one kappa row for shallow at 3.0 s, found 0"):
        pn.main(["--config", write(tmp_path, paper_config), "--seed", "0"])


def test_main_refuses_a_window_summary_without_the_primary_path(tmp_path, paper_config):
    path = paper_config["datasets"]["bci_iv_2b"]["latency_window_summary"].format(seed=0)
    lat = pd.read_csv(path)
    lat[lat["path"] != "decide"].to_csv(path, index=False)
    with pytest.raises(ValueError, match="no rows of path 'decide'"):
        pn.main(["--config", write(tmp_path, paper_config), "--seed", "0"])


def test_main_refuses_an_unknown_decoder_in_a_statistics_table(tmp_path, paper_config):
    path = f"{paper_config['datasets']['bci_iv_2a']['stats_dir']}/page.csv"
    page_ = pd.read_csv(path)
    page_.loc[0, stats.DECODER] = "fbcsp"
    page_.to_csv(path, index=False)
    with pytest.raises(ValueError, match="decoder 'fbcsp' is not in the config"):
        pn.main(["--config", write(tmp_path, paper_config), "--seed", "0"])


def test_load_subject_values_refuses_overlapping_decoders(tmp_path, paper_config):
    dataset = paper_config["datasets"]["bci_iv_2a"]
    deep = pd.read_csv(dataset["deep_results"].format(seed=0))
    deep.loc[0, stats.DECODER] = "csp_lda"
    deep.to_csv(dataset["deep_results"].format(seed=0), index=False)
    with pytest.raises(ValueError, match="both the classical and the deep"):
        pn.load_subject_values(dataset, 0, "kappa")


def test_per_file_refuses_an_empty_value_list(tmp_path):
    with pytest.raises(ValueError, match="no values"):
        pn.per_file(str(tmp_path / "x_{launch}.csv"), "launch", [], 0)


def test_p95_macros_refuse_a_thread_setting_without_rows(tmp_path, paper_config):
    dataset = dict(paper_config["datasets"]["bci_iv_2a"])
    cells = pd.read_csv(dataset["latency_cells"].replace("{launch}", "1").format(seed=0))
    only_single = tmp_path / "single_{launch}.csv"
    cells[cells["thread_setting"] == "single"].to_csv(str(only_single).replace("{launch}", "1"), index=False)
    dataset |= {"latency_cells": str(only_single), "latency_launches": [1]}
    with pytest.raises(ValueError, match="no 'multi' rows"):
        pn.p95_macros(pn.Numbers(), dataset, 0, paper_config)


def test_p95_macros_refuse_a_replay_night_without_the_subject(tmp_path, paper_config):
    dataset = dict(paper_config["datasets"]["bci_iv_2a"])
    (tmp_path / "bad.yaml").write_text("realtime:\n  rows_from_night: {2: 2}\n", encoding="utf-8")
    dataset["realtime_config"] = str(tmp_path / "bad.yaml")
    with pytest.raises(ValueError, match="subject 2"):
        pn.p95_macros(pn.Numbers(), dataset, 0, paper_config)


# --- ITR from the cue, peak times, offsets --------------------------------------------------------------


@pytest.mark.parametrize("itr, window, offset, expected", [
    (36.0, 0.5, 0.5, 18.0),       # half the rate when the offset equals the window
    (12.0, 3.0, 0.0, 12.0),       # no offset: T = W, unchanged
    (0.0, 1.0, 0.5, 0.0),         # zero stays zero
    (30.0, 1.0, 2.0, 10.0),
])
def test_itr_from_cue_rescales_by_window_over_window_plus_offset(itr, window, offset, expected):
    assert pn.itr_from_cue(itr, window, offset) == pytest.approx(expected)


@pytest.mark.parametrize("window, offset", [(0.0, 0.5), (-1.0, 0.5), (1.0, -0.1)])
def test_itr_from_cue_refuses_a_non_positive_window_or_negative_offset(window, offset):
    with pytest.raises(ValueError, match="must be positive"):
        pn.itr_from_cue(10.0, window, offset)


@pytest.mark.parametrize("n, floor", [(9, 0.00390625), (1, 1.0), (7, 2 / 128)])
def test_exact_wilcoxon_floor_is_two_over_two_to_the_n(n, floor):
    assert pn.exact_wilcoxon_floor(n) == pytest.approx(floor)


def test_exact_wilcoxon_floor_refuses_no_differences():
    with pytest.raises(ValueError, match="at least one"):
        pn.exact_wilcoxon_floor(0)


def test_wilcoxon_floor_holm_is_capped_at_one(tmp_path, paper_config):
    dataset = dict(paper_config["datasets"]["bci_iv_2a"])
    path = f"{dataset['stats_dir']}/wilcoxon.csv"
    pd.read_csv(path).assign(n_nonzero=1).to_csv(path, index=False)   # floor 1.0, times six pairs, prints 1.000
    numbers = pn.Numbers()
    pn.wilcoxon_floor_macros(numbers, dataset, 0, paper_config)
    assert {r["macro"]: r["value"] for r in numbers.rows}["wilcoxonFloorHolmA"] == "1.000"


@pytest.mark.parametrize("change, message", [
    (lambda w: w.assign(method="permutation"), "no rows of the exact test"),
    (lambda w: w.iloc[1:], "number of pairs differs"),
])
def test_wilcoxon_floor_refuses_no_exact_rows_or_uneven_pairs(tmp_path, paper_config, change, message):
    dataset = dict(paper_config["datasets"]["bci_iv_2a"])
    path = f"{dataset['stats_dir']}/wilcoxon.csv"
    change(pd.read_csv(path)).to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        pn.wilcoxon_floor_macros(pn.Numbers(), dataset, 0, paper_config)


def test_pseudo_online_macros_refuse_a_missing_cell_a_short_curve_and_no_mean_rows(tmp_path, paper_config):
    dataset = dict(paper_config["datasets"]["bci_iv_2a"])
    path = dataset["pseudo_online"].format(seed=0)
    table = pd.read_csv(path)
    cell = (table[stats.DECODER] == "shallow") & (table[stats.WINDOW] == 3.0)
    table[~cell].to_csv(path, index=False)
    with pytest.raises(ValueError, match="no pseudo-online rows for shallow at 3.0 s"):
        pn.pseudo_online_macros(pn.Numbers(), dataset, 0, paper_config)
    table[~(cell & (table["time_since_cue_s"] > 3.95))].to_csv(path, index=False)
    with pytest.raises(ValueError, match="ends at 3.9 s, not 4.0 s"):
        pn.pseudo_online_macros(pn.Numbers(), dataset, 0, paper_config)
    table[table[stats.SUBJECT].notna()].to_csv(path, index=False)
    with pytest.raises(ValueError, match="no mean rows"):
        pn.pseudo_online_macros(pn.Numbers(), dataset, 0, paper_config)


def test_pseudo_online_macros_refuse_a_curve_without_the_next_peak_bin(tmp_path, paper_config):
    dataset = dict(paper_config["datasets"]["bci_iv_2a"])
    path = dataset["pseudo_online"].format(seed=0)
    table = pd.read_csv(path)
    gap = ((table[stats.DECODER] == "csp_lda") & (table[stats.WINDOW] == 0.5)
           & ((table["time_since_cue_s"] - 1.5).abs() < 1e-9))   # the 1 s window peaks at 1.5 s
    table[~gap].to_csv(path, index=False)
    with pytest.raises(ValueError, match="no bin at 1.5 s"):
        pn.pseudo_online_macros(pn.Numbers(), dataset, 0, paper_config)


def test_itr_cue_macros_refuse_a_missing_cell(tmp_path, paper_config):
    dataset = dict(paper_config["datasets"]["bci_iv_2b"])
    summary = pd.read_csv(dataset["figure_summary"])
    summary[~((summary[stats.DECODER] == "eegnet") & (summary[stats.WINDOW] == 1.0))].to_csv(dataset["figure_summary"], index=False)
    with pytest.raises(ValueError, match="expected one itr_bits_per_min row for eegnet at 1.0 s, found 0"):
        pn.itr_cue_macros(pn.Numbers(), dataset, 0, paper_config)


def test_checkpoint_macros_refuse_a_missing_early_column_or_decoder(tmp_path, paper_config):
    dataset = dict(paper_config["datasets"]["bci_iv_2a"])
    config = copy.deepcopy(paper_config)
    config["checkpoints"]["early_epoch"] = 3
    with pytest.raises(ValueError, match="no column 'n_kept_epoch_le_3'"):
        pn.checkpoint_macros(pn.Numbers(), dataset, 0, config)
    table = pd.read_csv(dataset["checkpoint_summary"])
    table[table[stats.DECODER] != "shallow"].to_csv(dataset["checkpoint_summary"], index=False)
    with pytest.raises(ValueError, match="no rows for shallow"):
        pn.checkpoint_macros(pn.Numbers(), dataset, 0, paper_config)


def test_paper_config_window_offset_matches_every_protocol_config():
    # the post-hoc ITR from the cue uses each dataset's own offset; it must be the one the windows were cut with
    for name in ("classical_2a.yaml", "deep_2a.yaml", "classical_2b.yaml", "deep_2b.yaml"):
        offset = load_config(REPO_ROOT / "configs" / name)["windows"]["offset_s"]
        for dataset in CONFIG["datasets"].values():
            entry = dataset["window_offset"]
            assert pn.config_lookup(load_config(REPO_ROOT / entry["config"]), entry["key"]) == offset


def test_constants_printed_once_hold_for_both_datasets():
    # \poBinS is read from the 2a replay config and \collapseSharePct from the 2a deep config, printed for both datasets
    def value(name, key):
        return pn.config_lookup(load_config(REPO_ROOT / "configs" / name), key)
    assert value("replay_2a.yaml", "scoring.time_bin_s") == value("replay_2b.yaml", "scoring.time_bin_s")
    assert (value("deep_2a.yaml", "checkpoint_report.collapse_share")
            == value("deep_2b.yaml", "checkpoint_report.collapse_share"))
    assert CONFIG["checkpoints"]["early_epoch"] in value("deep_2a.yaml", "checkpoint_report.early_epochs")


def test_worst_decision_splits_the_largest_end_to_end_delay_into_parts_that_add_up():
    raw = stages_raw(1, [0.0, 10.0], [0.001, 10.05], [0.002, 10.06], [0.003, 10.063], [0.004, 10.1404], 2.0)
    split = pn.worst_decision(raw)
    assert split["Total"] == pytest.approx(140.4)
    assert sum(split[k] for k in pn.WORST_PARTS) == pytest.approx(split["Total"])
    assert (split["PushLate"], split["Command"], split["Inference"]) == (pytest.approx(50), pytest.approx(77.4), 2.0)


def test_worst_decision_refuses_an_empty_table():
    with pytest.raises(ValueError, match="no decisions"):
        pn.worst_decision(stages_raw(1, [], [], [], [], [], 1.0))


def test_checkpoint_macros_refuse_a_summary_without_the_early_accuracy_column(tmp_path, paper_config):
    dataset = dict(paper_config["datasets"]["bci_iv_2a"])
    table = pd.read_csv(dataset["checkpoint_summary"]).drop(columns="mean_accuracy_kept_epoch_le_10")
    table.to_csv(tmp_path / "ck.csv", index=False)
    dataset["checkpoint_summary"] = str(tmp_path / "ck.csv")
    with pytest.raises(ValueError, match="mean_accuracy_kept_epoch_le_10"):
        pn.checkpoint_macros(pn.Numbers(), dataset, 0, paper_config)
