"""Tests for the replay delay budget on synthetic rows."""

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import replay_budget as rb

REPLAY_CONFIG = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
STAGES = REPLAY_CONFIG["budget"]["stages"]
TOTAL = REPLAY_CONFIG["budget"]["total_stage"]
DECODERS = ["csp_lda", "eegnet"]
WINDOWS = [0.5, 1.0]
ALLOWANCE = float(REPLAY_CONFIG["budget"]["filter_delay_allowance_ms"])
# per stage: p50 in ms (inference scales with the decoder and the window); p99 = 2 x p50
BASE = {"transport": 0.1, "filter": 0.1, "window_copy": 0.02, "command_transport": 0.2}
INFERENCE = {"csp_lda": 0.5, "eegnet": 1.0}


def p50(stage, decoder, window, subject):
    if stage == "inference":
        return INFERENCE[decoder] * (1 + window) * (1 + 0.1 * subject)
    return BASE[stage]


def night_table(subjects, night, scale=1.0):
    out = []
    for subject in subjects:
        for decoder in DECODERS:
            for window in WINDOWS:
                row = {"subject": subject, "decoder": decoder, "window_s": window, "run": 0,
                       "model_sha256": f"{decoder}-{window}-{subject}", "consumer_cpu_perf_pinned_pct": 98.0 * scale,
                       "consumer_cpu_perf_total_pct": 100.0, "n_backlog": night}
                for stage in STAGES:
                    row[f"{stage}_p50_ms"] = p50(stage, decoder, window, subject) * scale
                    row[f"{stage}_p99_ms"] = 2 * p50(stage, decoder, window, subject) * scale
                row[f"{TOTAL}_p50_ms"] = 2 * sum(row[f"{s}_p50_ms"] for s in STAGES)   # includes the waits between stages
                row[f"{TOTAL}_p99_ms"] = 2 * sum(row[f"{s}_p99_ms"] for s in STAGES)
                out.append(row)
    return pd.DataFrame(out)


def make_latency_table(subjects, launches=(1, 2)):
    out = []
    for launch in launches:
        for subject in subjects:
            for decoder in DECODERS:
                for window in WINDOWS:
                    for thread, path in (("single", "decide"), ("multi", "decide"), ("single", "wrapper")):
                        value = p50("inference", decoder, window, subject) / 2 * (1 + 0.1 * (launch - 1))
                        out.append({"subject": subject, "launch": launch, "decoder": decoder, "window_s": window,
                                    "thread_setting": thread, "path": path, "p50_ms": value, "p99_ms": 2 * value,
                                    "cpu_perf_pinned_pct": 120.0 if thread == "single" else np.nan,
                                    "cpu_perf_total_pct": 115.0, "model_sha256": f"{decoder}-{window}-{subject}"})
    return pd.DataFrame(out)


TABLES = {1: night_table([1, 2, 3], 1), 2: night_table([3, 4], 2, scale=2.0)}
ROWS_FROM_NIGHT = {1: 1, 2: 1, 3: 2, 4: 2}


def test_final_nights_takes_the_last_night_listing_a_subject():
    assert rb.final_nights({1: [1, 2, 3], 2: [3, 4], 3: [3]}) == {1: 1, 2: 1, 3: 3, 4: 2}
    assert rb.final_nights({2: [1], 1: [1]}) == {1: 2}   # by night number, not by mapping order


def test_select_rows_takes_each_subject_from_its_night():
    rows = rb.select_rows(TABLES, ROWS_FROM_NIGHT)
    assert len(rows) == 4 * len(DECODERS) * len(WINDOWS)
    assert dict(rows.groupby("subject")["night"].first()) == ROWS_FROM_NIGHT
    s3 = rows[(rows.subject == 3) & (rows.decoder == "csp_lda") & (rows.window_s == 0.5)].iloc[0]
    assert s3["inference_p50_ms"] == pytest.approx(2 * p50("inference", "csp_lda", 0.5, 3))   # night 2's values
    assert not rows.duplicated(["subject", "decoder", "window_s", "run"]).any()


def test_select_rows_guards():
    with pytest.raises(ValueError, match="night 3 has no rows"):
        rb.select_rows(TABLES, ROWS_FROM_NIGHT | {4: 3})
    with pytest.raises(ValueError, match="no rows in night 1"):
        rb.select_rows(TABLES, ROWS_FROM_NIGHT | {4: 1})
    short = {1: TABLES[1], 2: TABLES[2][TABLES[2].window_s == 0.5]}   # subject 4 lacks the 1 s cells
    with pytest.raises(ValueError, match="same cells"):
        rb.select_rows(short, ROWS_FROM_NIGHT)


def test_night_rows_requires_the_subject_in_that_night():
    config = copy.deepcopy(REPLAY_CONFIG)
    config["realtime"]["rows_from_night"][1] = 2   # subject 1 was not replayed in night 2
    with pytest.raises(ValueError, match="subject 1 was not replayed in night 2"):
        rb.night_rows(config, REPLAY_CONFIG["models"]["seed"])


def test_night_rows_requires_the_last_night_listing_each_subject():
    config = copy.deepcopy(REPLAY_CONFIG)
    config["realtime"]["rows_from_night"][5] = 2   # subject 5 was replayed in night 2, but night 3 supersedes it
    with pytest.raises(ValueError, match="last night"):
        rb.night_rows(config, REPLAY_CONFIG["models"]["seed"])


def cells():
    return rb.cell_budget(rb.select_rows(TABLES, ROWS_FROM_NIGHT), STAGES, TOTAL, ALLOWANCE)


def test_cell_budget_sums_the_measured_p99s_and_leaves_the_margin():
    table = cells()
    row = table[(table.subject == 1) & (table.decoder == "eegnet") & (table.window_s == 0.5)].iloc[0]
    expected_sum = 2 * sum(p50(s, "eegnet", 0.5, 1) for s in STAGES)
    assert row["measured_p99_ms"] == pytest.approx(expected_sum)
    assert row["margin_ms"] == pytest.approx(500 - expected_sum - ALLOWANCE)
    assert row["window_dominates"] and row["window_ms"] == 500 and row["night"] == 1
    assert row[f"{TOTAL}_p99_ms"] > row["measured_p99_ms"]   # the total is reported, not summed
    with pytest.raises(ValueError, match="must not be among"):
        rb.cell_budget(TABLES[1], [*STAGES, TOTAL], TOTAL, ALLOWANCE)
    with pytest.raises(ValueError, match="missing"):
        rb.cell_budget(TABLES[1].drop(columns="filter_p99_ms"), STAGES, TOTAL, ALLOWANCE)


def test_cell_budget_flags_a_window_that_does_not_dominate():
    table = rb.cell_budget(rb.select_rows(TABLES, ROWS_FROM_NIGHT), STAGES, TOTAL, allowance_ms=499.0)
    half_second = table[table.window_s == 0.5]
    assert not half_second["window_dominates"].any() and (half_second["margin_ms"] < 0).all()
    assert table[table.window_s == 1.0]["window_dominates"].all()


def test_budget_table_medians_largest_tails_and_margin_range():
    table = rb.budget_table(cells(), STAGES, TOTAL, (32.0, 125.0), [0, 100])
    assert len(table) == len(DECODERS) * len(WINDOWS)
    row = table[(table.decoder == "csp_lda") & (table.window_s == 1.0)].iloc[0]
    values = [p50("inference", "csp_lda", 1.0, s) * (2.0 if ROWS_FROM_NIGHT[s] == 2 else 1.0) for s in (1, 2, 3, 4)]
    assert row["inference_p50_ms"] == pytest.approx(np.median(values))
    assert row["inference_p99_ms"] == pytest.approx(2 * max(values))
    assert row["measured_p50_ms"] == pytest.approx(sum(row[f"{s}_p50_ms"] for s in STAGES))
    assert row["measured_p99_ms"] == pytest.approx(cells().query("decoder == 'csp_lda' and window_s == 1.0")
                                                   ["measured_p99_ms"].max())
    assert row["margin_min_ms"] <= row["margin_median_ms"] <= row["margin_max_ms"]
    assert (row["nights"], row["n_subjects"], row["window_dominates"]) == ("1,2", 4, True)
    assert (row["filter_delay_min_ms"], row["filter_delay_max_ms"], row["step_wait_max_ms"]) == (32.0, 125.0, 100)


def test_rule_table_names_the_limiting_subject():
    rule = rb.rule_table(cells())
    row = rule[(rule.decoder == "eegnet") & (rule.window_s == 0.5)].iloc[0]
    assert (row["limiting_subject"], row["limiting_night"]) == (4, 2)   # slowest: subject 4, doubled in night 2
    assert row["n_subjects_dominated"] == row["n_subjects"] == 4 and row["window_dominates"]
    assert row["margin_min_ms"] == pytest.approx(cells()["margin_ms"].min())


def test_consistency_table_ratios_gaps_and_cpu_readings():
    rows = rb.select_rows(TABLES, ROWS_FROM_NIGHT)
    table = rb.consistency_table(rows, make_latency_table([1, 2, 3, 4]).query("thread_setting == 'single' and path == 'decide'"),
                                 "inference")
    assert len(table) == len(rows) * 2 and set(table.launch) == {1, 2}
    row = table[(table.subject == 1) & (table.decoder == "csp_lda") & (table.window_s == 0.5) & (table.launch == 1)].iloc[0]
    assert row["ratio_p50"] == pytest.approx(2.0) and row["ratio_p99"] == pytest.approx(2.0)
    assert row["gap_p50_ms"] == pytest.approx(p50("inference", "csp_lda", 0.5, 1) / 2)
    assert row["perf_ratio"] == pytest.approx(98.0 / 120.0)
    assert row["ratio_p50_at_bench_perf"] == pytest.approx(2.0 * 98.0 / 120.0)
    launch2 = table[(table.subject == 1) & (table.decoder == "csp_lda") & (table.window_s == 0.5) & (table.launch == 2)].iloc[0]
    assert launch2["ratio_p50"] == pytest.approx(2.0 / 1.1)
    assert "bench_model_sha256" not in table.columns


def test_consistency_table_guards():
    rows = rb.select_rows(TABLES, ROWS_FROM_NIGHT)
    latency_table = make_latency_table([1, 2, 3, 4]).query("thread_setting == 'single' and path == 'decide'")
    with pytest.raises(ValueError, match="without a latency-benchmark row"):
        rb.consistency_table(rows, latency_table[latency_table.subject != 4], "inference")
    with pytest.raises(ValueError, match="same latency-benchmark launches"):
        rb.consistency_table(rows, latency_table[~((latency_table.subject == 4) & (latency_table.launch == 2))], "inference")
    other_model = latency_table.assign(model_sha256=latency_table.model_sha256.where(latency_table.subject != 2, "refit"))
    with pytest.raises(ValueError, match="SHA-256"):
        rb.consistency_table(rows, other_model, "inference")


def test_consistency_summary_per_decoder_window_launch():
    rows = rb.select_rows(TABLES, ROWS_FROM_NIGHT)
    table = rb.consistency_table(rows, make_latency_table([1, 2, 3, 4]).query("thread_setting == 'single' and path == 'decide'"),
                                 "inference")
    summary = rb.consistency_summary(table)
    assert len(summary) == len(DECODERS) * len(WINDOWS) * 2
    row = summary[(summary.decoder == "eegnet") & (summary.window_s == 1.0) & (summary.launch == 1)].iloc[0]
    assert row["n_subjects"] == 4 and row["nights"] == "1,2"
    assert row["ratio_p50_min"] == pytest.approx(2.0) and row["ratio_p50_max"] == pytest.approx(4.0)   # night 2 doubled
    assert all(f"{c}_{a}" in summary.columns for c in rb.SUMMARISED for a in ("median", "min", "max"))


def test_latency_benchmark_rows_keep_the_consumer_setting_only(tmp_path):
    for launch in (1, 2):
        make_latency_table([1]).query("launch == @launch").to_csv(tmp_path / f"l{launch}.csv", index=False)
    consistency = {"latency_rows": str(tmp_path / "l{launch}.csv"), "launches": [1, 2], "thread_setting": "single",
                   "path": "decide"}
    rows = rb.latency_benchmark_rows(consistency, 0)
    assert set(rows.thread_setting) == {"single"} and set(rows.path) == {"decide"} and len(rows) == 2 * 4
    with pytest.raises(ValueError, match="no latency-benchmark rows"):
        rb.latency_benchmark_rows(consistency | {"path": "none"}, 0)


def test_main_writes_every_output_once(tmp_path):
    config = copy.deepcopy(REPLAY_CONFIG)
    for night, table in TABLES.items():
        table.to_csv(tmp_path / f"night{night}.csv", index=False)
    for launch in (1, 2):
        make_latency_table([1, 2, 3, 4]).query("launch == @launch").to_csv(tmp_path / f"latency{launch}.csv", index=False)
    pd.DataFrame({"freq_hz": [8, 20, 30], "group_delay_ms": [124.6, 32.0, 40.0], "band_low_hz": 8,
                  "band_high_hz": 30}).to_csv(tmp_path / "delay.csv", index=False)
    config["realtime"] |= {"nights": {1: [1, 2, 3], 2: [3, 4]}, "rows_from_night": ROWS_FROM_NIGHT,
                           "output": str(tmp_path / "night{night}.csv"),
                           "raw_output": str(tmp_path / "raw{night}.csv.gz")}
    config["budget"] |= {"filter_delay": str(tmp_path / "delay.csv"), "cells_output": str(tmp_path / "cells.csv"),
                         "output": str(tmp_path / "budget.csv"), "rule_output": str(tmp_path / "rule.csv")}
    config["consistency"] |= {"latency_rows": str(tmp_path / "latency{launch}.csv"),
                              "output": str(tmp_path / "cons.csv"), "summary_output": str(tmp_path / "cons_summary.csv")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    rb.main(["--config", str(path), "--seed", str(REPLAY_CONFIG["models"]["seed"])])
    for name in ("cells", "budget", "rule", "cons", "cons_summary"):
        table = pd.read_csv(tmp_path / f"{name}.csv")
        assert {"seed", "config", "git_commit", "git_dirty"} <= set(table.columns), name
    assert pd.read_csv(tmp_path / "rule.csv")["window_dominates"].all()
    assert len(pd.read_csv(tmp_path / "cons.csv")) == 4 * len(DECODERS) * len(WINDOWS) * 2
    with pytest.raises(FileExistsError):
        rb.main(["--config", str(path), "--seed", str(REPLAY_CONFIG["models"]["seed"])])
