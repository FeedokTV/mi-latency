"""Tests for the figure script."""

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from mi_latency import stats
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import make_figures
from mi_latency.scripts.make_figures import POST_HOC_LINE, STYLE, window_summary

CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")


def fake(decoders, seeds, windows=(0.5, 1.0, 2.0), n_subjects=9, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame([{stats.SUBJECT: s, stats.DECODER: d, stats.WINDOW: w, "seed": k,
                          "kappa": 0.2 + 0.1 * w + rng.normal(scale=0.05), "itr_bits_per_min": 20 / w}
                         for s in range(1, n_subjects + 1) for d in decoders for w in windows for k in seeds])


def test_window_summary_means_subject_means_and_brackets_them():
    scores = fake(["eegnet"], seeds=[0, 1, 2])
    summary = window_summary(scores, "kappa", 500, 0.95, np.random.default_rng(0))
    expected = stats.subject_means(scores, "kappa").groupby(stats.WINDOW).kappa.mean()
    np.testing.assert_allclose(summary.sort_values(stats.WINDOW)["mean"], expected.to_numpy())
    assert (summary.lower <= summary["mean"]).all() and (summary["mean"] <= summary.upper).all()
    assert (summary.n_subjects == 9).all()


def test_decoders_differ_without_colour():
    assert len({marker for _, _, marker, _ in STYLE.values()}) == len(STYLE)
    assert len({str(line) for _, _, _, line in STYLE.values()} | {str(POST_HOC_LINE)}) == len(STYLE) + 1


def test_summaries_are_computed_once_per_procedure_and_metric():
    windows = [0.5, 1.0, 2.0]
    scores = fake(["csp_lda", "tangent_space", "eegnet", "shallow"], [0, 1], windows)
    fixed_epochs = fake(["eegnet", "shallow"], [0, 1], windows, seed=5)
    summary = make_figures.figure_summaries(scores, fixed_epochs, CONFIG["figures"] | {"bootstrap_resamples": 200},
                                            np.random.default_rng(0))
    counts = summary.groupby(["procedure", "metric"]).size().to_dict()
    assert counts == {(make_figures.PRIMARY, "kappa"): 12, (make_figures.PRIMARY, "itr_bits_per_min"): 12,
                      (make_figures.FIXED_EPOCHS, "kappa"): 6}
    fixed_epochs_kappa = summary[summary.procedure == make_figures.FIXED_EPOCHS].sort_values(["decoder", "window_s"])["mean"]
    expected = stats.subject_means(fixed_epochs, "kappa").groupby(["decoder", "window_s"]).kappa.mean()
    np.testing.assert_allclose(fixed_epochs_kappa, expected.to_numpy())


def test_main_writes_both_figures_in_every_format(tmp_path):
    windows = CONFIG["windows"]["lengths_s"]
    fake(["csp_lda", "tangent_space"], [0], windows).to_csv(tmp_path / "classical.csv", index=False)
    for seed in (0, 1):
        fake(["eegnet", "shallow"], [seed], windows, seed=seed).to_csv(tmp_path / f"deep_{seed}.csv", index=False)
        fake(["eegnet", "shallow"], [seed], windows, seed=10 + seed).to_csv(tmp_path / f"fixed_epochs_{seed}.csv", index=False)
    config = copy.deepcopy(CONFIG)
    config["offline"] |= {"seeds": [0, 1], "output": str(tmp_path / "deep_{seed}.csv")}
    config["statistics"]["classical_results"] = str(tmp_path / "classical.csv")
    config["figures"] |= {"fixed_epochs_results": str(tmp_path / "fixed_epochs_{seed}.csv"), "bootstrap_resamples": 200,
                          "fig1": str(tmp_path / "fig" / "fig1"), "fig1b": str(tmp_path / "fig" / "fig1b"),
                          "summary_output": str(tmp_path / "fig" / "summary.csv")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    make_figures.main(["--config", str(path), "--seed", "0"])
    for stem in ("fig1", "fig1b"):
        for fmt in config["figures"]["formats"]:
            assert (tmp_path / "fig" / f"{stem}.{fmt}").stat().st_size > 0
    summary = pd.read_csv(tmp_path / "fig" / "summary.csv")
    assert {"git_commit", "git_dirty", "seed", "pkg_matplotlib"} <= set(summary.columns)
    assert len(summary) == 2 * 4 * len(windows) + 2 * len(windows)  # primary kappa + ITR, fixed-epoch kappa


def test_main_without_post_hoc_results_writes_fig1_only(tmp_path):
    windows = CONFIG["windows"]["lengths_s"]
    fake(["csp_lda", "tangent_space"], [0], windows).to_csv(tmp_path / "classical.csv", index=False)
    fake(["eegnet", "shallow"], [0], windows, seed=3).to_csv(tmp_path / "deep_0.csv", index=False)
    config = copy.deepcopy(CONFIG)
    config["offline"] |= {"seeds": [0], "output": str(tmp_path / "deep_{seed}.csv")}
    config["statistics"]["classical_results"] = str(tmp_path / "classical.csv")
    config["figures"] = {k: v for k, v in config["figures"].items() if k not in ("fixed_epochs_results", "fig1b")}
    config["figures"] |= {"bootstrap_resamples": 200, "fig1": str(tmp_path / "fig" / "fig4"),
                          "summary_output": str(tmp_path / "fig" / "summary.csv")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    make_figures.main(["--config", str(path), "--seed", "0"])
    assert (tmp_path / "fig" / "fig4.png").stat().st_size > 0
    assert not list((tmp_path / "fig").glob("fig1b*"))
    summary = pd.read_csv(tmp_path / "fig" / "summary.csv")
    assert set(summary.procedure) == {make_figures.PRIMARY}
    assert len(summary) == 2 * 4 * len(windows)


# --- Fig. 2 (latency) ---------------------------------------------------------------------------------------------

LATENCY_CONFIG = load_config(REPO_ROOT / "configs" / "latency_2a.yaml")


def delay_table(band=(8, 30)):
    freqs = range(1, 41)
    return pd.DataFrame({"freq_hz": freqs, "group_delay_ms": [200.0 - f for f in freqs],
                         "band_low_hz": band[0], "band_high_hz": band[1]})


def test_filter_delay_band_uses_the_pass_band_only():
    assert make_figures.filter_delay_band(delay_table()) == (170.0, 192.0)   # 200 - 30, 200 - 8
    with pytest.raises(ValueError, match="pass band"):
        make_figures.filter_delay_band(delay_table(band=(50, 60)))


def p50(thread, path, decoder, window):
    base = {"tangent_space": 0.6, "csp_lda": 0.3, "eegnet": 1.1, "shallow": 0.9}[decoder]
    return base * (1 + window) * (1.5 if thread == "multi" else 1.0) * (100 if path == "wrapper" else 1)


def latency_summary(windows=(0.5, 1.0, 3.0)):
    return pd.DataFrame([{"thread_setting": t, "path": p, "decoder": d, "window_s": w, "n_rows": 18,
                          "median_p50_ms": p50(t, p, d, w), "max_p99_ms": 3 * p50(t, p, d, w) + w}
                         for t in ("single", "multi") for p in ("decide", "wrapper") for d in STYLE for w in windows])


TITLES = make_figures.thread_titles(LATENCY_CONFIG["timing"]["thread_settings"], LATENCY_CONFIG["timing"]["primary_thread_setting"])


def draw_fig2(summary, band=(32.0, 125.0), step=100):
    return make_figures.figure_2(summary, band, "filter band", step, "decide", "median_p50_ms", "max_p99_ms",
                                 TITLES, LATENCY_CONFIG["figures"])


def test_filter_band_label_names_the_single_pass_band():
    assert make_figures.filter_band_label(delay_table()) == "filter group delay (8-30 Hz)"
    two_bands = pd.concat([delay_table(), delay_table(band=(4, 40))])
    with pytest.raises(ValueError, match="one pass band"):
        make_figures.filter_band_label(two_bands)


def test_thread_titles_from_the_settings_primary_first():
    settings = {"multi": {"n_threads": 8}, "single": {"n_threads": 1}}
    assert make_figures.thread_titles(settings, "single") == {"single": "1 thread (primary)",
                                                              "multi": "8 threads (secondary)"}
    assert list(make_figures.thread_titles(settings, "multi")) == ["multi", "single"]
    with pytest.raises(ValueError, match="primary"):
        make_figures.thread_titles(settings, "four")


def test_figure_2_one_panel_per_thread_setting_primary_path_only():
    axes = draw_fig2(latency_summary()).axes
    assert [ax.get_title() for ax in axes] == ["1 thread (primary)", "8 threads (secondary)"]
    assert all(ax.get_xscale() == ax.get_yscale() == "log" for ax in axes)
    assert len(axes[0].figure.legends[0].get_texts()) == len(STYLE)   # one entry per decoder, not per path


def test_figure_2_points_are_the_centre_and_whiskers_reach_the_tail():
    summary = latency_summary()
    axes = draw_fig2(summary).axes
    for ax, thread in zip(axes, TITLES):
        assert len(ax.containers) == len(STYLE)
        for container in ax.containers:
            decoder = next(d for d, style in STYLE.items() if style[0] == container.get_label())
            cells = summary[(summary.thread_setting == thread) & (summary.path == "decide")
                            & (summary.decoder == decoder)].sort_values("window_s")
            np.testing.assert_allclose(container.lines[0].get_ydata(), cells["median_p50_ms"])
            segments = container.lines[2][0].get_segments()
            np.testing.assert_allclose([seg[0][1] for seg in segments], cells["median_p50_ms"])
            np.testing.assert_allclose([seg[1][1] for seg in segments], cells["max_p99_ms"])


def test_figure_2_step_label_clears_the_filter_band():
    for band, step in (((32.0, 125.0), 100), ((10.0, 50.0), 100)):
        ax = draw_fig2(latency_summary(), band, step).axes[0]
        label = next(t for t in ax.texts if t.get_text().startswith("replay step"))
        assert label.get_position()[1] > max(band[1], step)


def test_main_draws_fig2_from_the_window_summary(tmp_path):
    latency_summary().to_csv(tmp_path / "summary_0.csv", index=False)
    delay_table().to_csv(tmp_path / "delay.csv", index=False)
    config = copy.deepcopy(LATENCY_CONFIG)
    config["h3"]["outputs"]["window_summary"] = str(tmp_path / "summary_{seed}.csv")
    config["figures"] |= {"filter_delay": str(tmp_path / "delay.csv"), "fig2": str(tmp_path / "fig" / "fig2")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    make_figures.main(["--config", str(path), "--seed", "0"])
    for fmt in config["figures"]["formats"]:
        assert (tmp_path / "fig" / f"fig2.{fmt}").stat().st_size > 0
    assert not (tmp_path / "fig" / "fig1.png").exists()


# --- Fig. 3 (replay) ---------------------------------------------------------------------------------------------

REPLAY_CONFIG = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
REPLAY_STAGES = REPLAY_CONFIG["budget"]["stages"]


def budget_table(windows=(0.5, 1.0, 3.0), decoders=tuple(STYLE)):
    inference = {"tangent_space": 1.3, "csp_lda": 0.6, "eegnet": 1.4, "shallow": 1.9}
    out = []
    for d in decoders:
        for w in windows:
            row = {"decoder": d, "window_s": w, "window_ms": w * 1000, "filter_delay_min_ms": 32.0,
                   "filter_delay_max_ms": 125.0, "step_wait_min_ms": 0, "step_wait_max_ms": 100, "allowance_ms": 125.0}
            for s in REPLAY_STAGES:
                row[f"{s}_p50_ms"] = inference[d] * (1 + w / 10) if s == "inference" else 0.1
                row[f"{s}_p99_ms"] = 2 * row[f"{s}_p50_ms"]
            row["measured_p50_ms"] = sum(row[f"{s}_p50_ms"] for s in REPLAY_STAGES)
            row["measured_p99_ms"] = sum(row[f"{s}_p99_ms"] for s in REPLAY_STAGES)
            out.append(row)
    return pd.DataFrame(out)


def draw_fig3(table):
    return make_figures.figure_3(table, REPLAY_STAGES, "inference", "filter band", REPLAY_CONFIG["budget"]["reference_bands_ms"],
                                 REPLAY_CONFIG["figures"])


def test_fixed_stage_styles_leave_out_the_decoder_stage_in_order():
    styles = make_figures.fixed_stage_styles(REPLAY_STAGES, "inference")
    assert list(styles) == [s for s in REPLAY_STAGES if s != "inference"]
    assert len({grey for grey, _ in styles.values()}) == len(styles)   # distinct greys
    with pytest.raises(ValueError, match="not one of the stages"):
        make_figures.fixed_stage_styles(REPLAY_STAGES, "arm")
    with pytest.raises(ValueError, match="at most"):
        make_figures.fixed_stage_styles([*REPLAY_STAGES, "a", "b"], "inference")


def test_budget_per_window_takes_the_largest_measured_tail():
    per_window = make_figures.budget_per_window(budget_table()).set_index("window_s")
    assert list(per_window.index) == [0.5, 1.0, 3.0]
    assert per_window.loc[0.5, "measured_p99_ms"] == pytest.approx(budget_table().query("window_s == 0.5")
                                                                   ["measured_p99_ms"].max())
    broken = budget_table()
    broken.loc[0, "step_wait_max_ms"] = 50
    with pytest.raises(ValueError, match="same for every"):
        make_figures.budget_per_window(broken)


def test_figure_3_two_panels_budget_and_measured_stages():
    table = budget_table()
    fig = draw_fig3(table)
    left, right = fig.axes
    assert left.get_ylim()[1] >= 3000 + 125 + 100   # the tallest budget bar with its step wait fits
    assert [t.get_text() for t in left.get_xticklabels()] == ["0.5", "1", "3"]
    labels = [t.get_text() for t in right.get_legend().get_texts()]
    assert set(labels) == {name for name, *_ in STYLE.values()} | {s.replace("_", " ") for s in REPLAY_STAGES
                                                                   if s != "inference"}
    assert right.get_ylim()[1] >= table["measured_p99_ms"].max()   # the whiskers fit
    left_labels = [t.get_text() for t in left.get_legend().get_texts()]
    assert any("window W" in l for l in left_labels) and any("step wait" in l for l in left_labels)


def test_figure_3_reads_in_black_and_white():
    assert set(make_figures.DECODER_HATCH) == set(STYLE)
    assert len(set(make_figures.DECODER_HATCH.values())) == len(STYLE)
    left, right = draw_fig3(budget_table()).axes
    bands = [p for p in left.patches if p.get_hatch() == make_figures.BAND_HATCH]
    assert len(bands) == len(REPLAY_CONFIG["budget"]["reference_bands_ms"])
    for decoder, (_, color, _, _) in STYLE.items():
        bars = [p for p in right.patches if p.get_facecolor()[:3] == pytest.approx(
            tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)), abs=1e-6)]
        assert bars and all((p.get_hatch() or "") == make_figures.DECODER_HATCH[decoder] for p in bars), decoder


def test_main_draws_fig3_from_the_budget_table(tmp_path):
    config = copy.deepcopy(REPLAY_CONFIG)
    budget_table().to_csv(tmp_path / "budget.csv", index=False)
    delay_table().to_csv(tmp_path / "delay.csv", index=False)
    config["budget"] |= {"output": str(tmp_path / "budget.csv"), "filter_delay": str(tmp_path / "delay.csv")}
    config["figures"] |= {"fig3": str(tmp_path / "fig" / "fig3")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    make_figures.main(["--config", str(path), "--seed", "0"])
    for fmt in config["figures"]["formats"]:
        assert (tmp_path / "fig" / f"fig3.{fmt}").exists()


# --- Fig. A and Fig. B (configs/paper.yaml) ----------------------------------------------------------------------

PAPER = load_config(REPO_ROOT / "configs" / "paper.yaml")
MARKERS = {marker for _, _, marker, _ in STYLE.values()}


def two_summaries(seed=0):
    settings = CONFIG["figures"] | {"bootstrap_resamples": 100}
    return {label: make_figures.figure_summaries(fake(list(STYLE), [0], seed=seed + i), None, settings,
                                                 np.random.default_rng(i))
            for i, label in enumerate(("BCI IV 2a", "BCI IV 2b"))}


def test_figure_a_one_row_per_dataset_titled_by_its_label():
    fig = make_figures.figure_a(two_summaries(), PAPER["figures"] | {"height_in": 4.8})
    axes = fig.get_axes()
    assert len(axes) == 4
    assert [ax.get_title() for ax in axes] == ["BCI IV 2a", "BCI IV 2a", "BCI IV 2b", "BCI IV 2b"]
    assert [ax.get_ylabel() for ax in axes[:2]] == [make_figures.METRIC_LABELS["kappa"],
                                                    make_figures.METRIC_LABELS["itr_bits_per_min"]]
    assert len(fig.legends) == 1 and len(fig.legends[0].get_texts()) == len(STYLE)
    with pytest.raises(ValueError, match="at least one dataset"):
        make_figures.figure_a({}, PAPER["figures"] | {"height_in": 4.8})


def test_figure_b_one_primary_panel_per_dataset():
    summaries = {"BCI IV 2a": latency_summary(), "BCI IV 2b": latency_summary()}
    lat = PAPER["latency"]
    fig = make_figures.figure_b(summaries, (32.0, 125.0), "filter", lat["step_ms"], lat["path"], "single",
                                lat["center"], lat["tail"], PAPER["figures"] | {"height_in": 2.8})
    axes = fig.get_axes()
    assert [ax.get_title() for ax in axes] == ["BCI IV 2a", "BCI IV 2b"]
    # one data line per decoder; its points are the single-thread decide p50 values, nothing from the 8-thread rows
    for ax in axes:
        lines = [l for l in ax.get_lines() if l.get_marker() in MARKERS]
        assert len(lines) == len(STYLE)
        drawn = sorted(round(float(min(l.get_ydata())), 6) for l in lines)
        assert drawn == pytest.approx(sorted(p50("single", "decide", d, 0.5) for d in STYLE))
    with pytest.raises(ValueError, match="no latency rows"):
        make_figures.figure_b({"x": latency_summary()}, (32.0, 125.0), "f", 100, "decide", "nope",
                              lat["center"], lat["tail"], PAPER["figures"] | {"height_in": 2.8})


def test_main_draws_fig_a_and_fig_b_from_the_paper_config(tmp_path):
    config = copy.deepcopy(PAPER)
    for name, summary in zip(config["datasets"], two_summaries().values()):
        summary.to_csv(tmp_path / f"{name}_curves.csv", index=False)
        latency_summary().to_csv(tmp_path / f"{name}_latency.csv", index=False)
        config["datasets"][name] |= {"figure_summary": str(tmp_path / f"{name}_curves.csv"),
                                     "latency_window_summary": str(tmp_path / f"{name}_latency.csv")}
    delay_table().to_csv(tmp_path / "delay.csv", index=False)
    config["figures"] |= {"filter_delay": str(tmp_path / "delay.csv"), "figA": str(tmp_path / "fig" / "figA"),
                          "figB": str(tmp_path / "fig" / "figB")}
    path = tmp_path / "paper.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    make_figures.main(["--config", str(path), "--seed", "0"])
    for stem in ("figA", "figB"):
        for fmt in config["figures"]["formats"]:
            assert (tmp_path / "fig" / f"{stem}.{fmt}").stat().st_size > 0


def pseudo_online_table(n_classes=(4,)):
    rows = [{stats.DECODER: d, stats.WINDOW: w, make_figures.TIME_COURSE: t, "accuracy_mean": 0.3, "n_classes": c}
            for d in ("tangent_space", "eegnet") for w in (0.5, 3.0) for t in (0.0, 0.1) for c in n_classes]
    rows.append({stats.DECODER: "eegnet", stats.WINDOW: 3.0, make_figures.TIME_COURSE: float("nan"),
                 "accuracy_mean": float("nan"), "n_classes": float("nan"), "max_kappa": 0.7})
    return pd.DataFrame(rows)


def test_time_course_rows_drop_the_competition_rows():
    rows = make_figures.time_course_rows(pseudo_online_table())
    assert rows[make_figures.TIME_COURSE].notna().all() and len(rows) == 8


def test_time_course_rows_refuse_mixed_classes_and_no_rows():
    with pytest.raises(ValueError, match="mixes class counts"):
        make_figures.time_course_rows(pseudo_online_table(n_classes=(2, 4)))
    with pytest.raises(ValueError, match="no time-course rows"):
        make_figures.time_course_rows(pseudo_online_table().iloc[-1:])


def test_window_greys_run_light_to_dark():
    greys = [float(g) for g in make_figures.window_greys(5)]
    assert greys == sorted(greys, reverse=True) and greys[-1] == 0.0
    assert make_figures.window_greys(1) == ["0.70"]
    with pytest.raises(ValueError):
        make_figures.window_greys(0)


def test_figure_s_pseudo_online_has_one_panel_per_dataset_and_decoder():
    course = make_figures.time_course_rows(pseudo_online_table())
    fig = make_figures.figure_s_pseudo_online({"2a": course, "2b": course}, {"width_in": 7, "height_in": 3})
    assert len(fig.axes) == 4
    with pytest.raises(ValueError):
        make_figures.figure_s_pseudo_online({}, {"width_in": 7, "height_in": 3})
