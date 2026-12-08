"""Paper figures from results/: window curves, decision latency, the replay delay budget, the merged paper figures
and the supplement's pseudo-online figure. Each config draws the figures it has settings for.

    uv run python -m mi_latency.scripts.make_figures --config configs/deep_2a.yaml --seed 0      # window curves
    uv run python -m mi_latency.scripts.make_figures --config configs/latency_2a.yaml --seed 0   # latency
    uv run python -m mi_latency.scripts.make_figures --config configs/replay_2a.yaml --seed 0    # delay budget
    uv run python -m mi_latency.scripts.make_figures --config configs/deep_2b.yaml --seed 0      # window curves, 2b
    uv run python -m mi_latency.scripts.make_figures --config configs/paper.yaml --seed 0        # merged figures
"""

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mi_latency import stats
from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.scripts.run_stats import load_scores

# Decoder -> (label, colour, marker, line style); markers and line styles keep decoders apart in black and white.
STYLE = {
    "tangent_space": ("Tangent space", "#2a78d6", "o", "-"),
    "csp_lda": ("CSP+LDA", "#eb6834", "s", (0, (6, 2))),
    "eegnet": ("EEGNet", "#1baf7a", "^", (0, (3, 1.5, 1, 1.5))),
    "shallow": ("ShallowConvNet", "#eda100", "D", (0, (3, 1, 1, 1, 1, 1))),
}
POST_HOC_LINE = (0, (1, 1))  # post-hoc curves: dotted with hollow markers
CLASSICAL = ("tangent_space", "csp_lda")
DEEP = ("eegnet", "shallow")
METRIC_LABELS = {"kappa": "Cohen's kappa", "itr_bits_per_min": "ITR (bits/min, T = W)"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DODGE_S = 0.06  # horizontal offset (s) between series at one window
PRIMARY, FIXED_EPOCHS = "primary", "fixed epochs (post hoc)"
PROCEDURE_LABELS = {PRIMARY: "primary", FIXED_EPOCHS: "fixed epochs"}  # legend text
DODGE_LOG = 0.012  # latency figure: offset between series, in log10 units of W
MS_PER_S = 1000
LATENCY_TICKS_MS = [0.1, 1, 10, 100, 1000]
LABEL_GAP = 1.1  # reference-line labels sit this factor above the line
# Budget figure: decoder-independent stages as a grey ramp with hatches, in pipeline order.
STAGE_GREYS = ["#c9c7c1", "#9c9a94", "#6e6c67", "#3d3c39"]
STAGE_HATCHES = ["////", "....", "", "\\\\\\\\"]
WINDOW_FILL, FILTER_FILL, BAND_FILL = "#e4e3df", "#ffffff", "#dde9f7"
BAND_HATCH = ".."  # reference bands hatched to differ from the W bars in black and white
DECODER_HATCH = {"tangent_space": "", "csp_lda": "//", "eegnet": "xx", "shallow": "\\\\"}
BAR_WIDTH, GROUP_WIDTH = 0.55, 0.8  # (a) bar width; (b) fraction of a slot shared by the decoders' bars
BAND_LABEL_MARGIN = 0.9  # room (in slots) left of the first bar for the band labels
LEGEND_HEADROOM = 1.5    # y-axis headroom above the tallest whisker, for the legend
BUDGET_HEADROOM = 1.3    # the same, above the tallest budget bar


def window_summary(scores: pd.DataFrame, metric: str, n_resamples: int, level: float,
                   rng: np.random.Generator) -> pd.DataFrame:
    """Per decoder x window: mean over subjects of the per-subject value and its bootstrap interval."""
    values = stats.subject_means(scores, metric)
    rows = []
    for (decoder, window), group in values.groupby([stats.DECODER, stats.WINDOW]):
        mean, lower, upper = stats.paired_bootstrap(group[metric].to_numpy(), n_resamples, level, rng)
        rows.append({stats.DECODER: decoder, stats.WINDOW: window, "metric": metric, "n_subjects": len(group),
                     "mean": mean, "lower": lower, "upper": upper})
    return pd.DataFrame(rows)


def figure_summaries(scores: pd.DataFrame, fixed_epochs: pd.DataFrame | None, settings: Mapping[str, Any],
                     rng: np.random.Generator) -> pd.DataFrame:
    """Every plotted value: primary kappa and ITR, plus post-hoc fixed-epoch kappa when `fixed_epochs` is given."""
    args = settings["bootstrap_resamples"], settings["bootstrap_level"], rng
    parts = [window_summary(scores, metric, *args).assign(procedure=PRIMARY) for metric in METRIC_LABELS]
    if fixed_epochs is not None:
        parts.append(window_summary(fixed_epochs, "kappa", *args).assign(procedure=FIXED_EPOCHS))
    return pd.concat(parts, ignore_index=True)


def _style_axes(ax, metric: str, windows: Sequence[float]) -> None:
    ax.set_xticks(list(windows), [f"{w:g}" for w in windows])
    ax.set_xlabel("window length W (s)")
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.grid(True, color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def _plot_series(ax, rows: pd.DataFrame, decoder: str, offset: float, post_hoc: bool = False,
                 label: str | None = None) -> None:
    name, color, marker, line = STYLE[decoder]
    rows = rows.sort_values(stats.WINDOW)
    x = rows[stats.WINDOW].to_numpy() + offset
    ax.errorbar(x, rows["mean"], yerr=[rows["mean"] - rows["lower"], rows["upper"] - rows["mean"]],
                color=color, marker=marker, ls=POST_HOC_LINE if post_hoc else line, lw=1.4, ms=5, capsize=2,
                elinewidth=0.8, mfc="white" if post_hoc else color, mec=color, label=label or name)


def _offsets(n: int) -> list[float]:
    return [(i - (n - 1) / 2) * DODGE_S for i in range(n)]


def _select(summary: pd.DataFrame, procedure: str, metric: str, decoder: str) -> pd.DataFrame:
    return summary[(summary.procedure == procedure) & (summary.metric == metric)
                   & (summary[stats.DECODER] == decoder)]


def _window_row(axes: Sequence[plt.Axes], summary: pd.DataFrame) -> list[str]:
    """One panel per metric of the primary rows; returns the decoders drawn."""
    primary = summary[summary.procedure == PRIMARY]
    windows = sorted(primary[stats.WINDOW].unique())
    decoders = [d for d in STYLE if d in set(primary[stats.DECODER])]
    for ax, metric in zip(axes, METRIC_LABELS):
        for decoder, offset in zip(decoders, _offsets(len(decoders))):
            _plot_series(ax, _select(summary, PRIMARY, metric, decoder), decoder, offset)
        _style_axes(ax, metric, windows)
    return decoders


def figure_1(summary: pd.DataFrame, settings: Mapping[str, Any]) -> plt.Figure:
    """Kappa and ITR against the window."""
    fig, axes = plt.subplots(1, 2, figsize=(settings["width_in"], settings["height_in"]))
    decoders = _window_row(axes, summary)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=len(decoders),
               loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def figure_a(summaries: Mapping[str, pd.DataFrame], settings: Mapping[str, Any]) -> plt.Figure:
    """Kappa and ITR against the window, one row per dataset (label -> figure summary)."""
    if not summaries:
        raise ValueError("Fig. A needs at least one dataset")
    fig, axes = plt.subplots(len(summaries), 2, figsize=(settings["width_in"], settings["height_in"]), squeeze=False)
    decoders: list[str] = []
    for row, (label, summary) in zip(axes, summaries.items()):
        decoders = _window_row(row, summary)
        for ax in row:
            ax.set_title(label, fontsize=8)
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=len(decoders),
               loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def figure_1b(summary: pd.DataFrame, settings: Mapping[str, Any]) -> plt.Figure:
    """Kappa against the window, one panel per deep decoder: primary and fixed-epoch curves, classical as reference."""
    fig, axes = plt.subplots(1, 2, figsize=(settings["width_in"], settings["height_in"]), sharey=True)
    windows = sorted(summary[stats.WINDOW].unique())
    for ax, deep in zip(axes, DEEP):
        series = [(d, PRIMARY, False) for d in CLASSICAL] + [(deep, PRIMARY, False), (deep, FIXED_EPOCHS, True)]
        for (decoder, procedure, post_hoc), offset in zip(series, _offsets(len(series))):
            label = f"{STYLE[decoder][0]}, {PROCEDURE_LABELS[procedure]}" if decoder == deep else STYLE[decoder][0]
            _plot_series(ax, _select(summary, procedure, "kappa", decoder), decoder, offset, post_hoc, label)
        _style_axes(ax, "kappa", windows)
        ax.set_title(STYLE[deep][0], fontsize=8)
        ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22))
    axes[1].set_ylabel("")
    fig.tight_layout()
    return fig


def filter_delay_band(delay: pd.DataFrame) -> tuple[float, float]:
    """(smallest, largest) group delay in ms over the pass band of the filter-delay table."""
    band = delay[(delay["freq_hz"] >= delay["band_low_hz"]) & (delay["freq_hz"] <= delay["band_high_hz"])]
    if band.empty:
        raise ValueError("no frequency of the filter-delay table lies in the pass band")
    return float(band["group_delay_ms"].min()), float(band["group_delay_ms"].max())


def filter_band_label(delay: pd.DataFrame) -> str:
    """Legend text of the filter-delay band; the table must hold a single pass band."""
    bands = delay[["band_low_hz", "band_high_hz"]].drop_duplicates()
    if len(bands) != 1:
        raise ValueError(f"the filter-delay table must have one pass band, found {len(bands)}")
    low, high = bands.iloc[0]
    return f"filter group delay ({low:g}-{high:g} Hz)"


def thread_titles(thread_settings: Mapping[str, Mapping[str, Any]], primary: str) -> dict[str, str]:
    """Panel title per thread setting, primary first."""
    if primary not in thread_settings:
        raise ValueError(f"primary thread setting {primary!r} is not among {list(thread_settings)}")
    order = [primary] + [name for name in thread_settings if name != primary]
    titles = {}
    for name in order:
        n = thread_settings[name]["n_threads"]
        titles[name] = f"{n} thread{'' if n == 1 else 's'} ({'primary' if name == primary else 'secondary'})"
    return titles


def _latency_panel(ax, rows: pd.DataFrame, decoders: Sequence[str], windows: Sequence[float],
                   delay_band_ms: tuple[float, float], band_label: str, step_ms: float, center: str, tail: str,
                   title: str) -> None:
    """One log-log latency panel: reference band and lines, then per decoder `center` points with whiskers to `tail`."""
    w = np.array([windows[0] / 1.2, windows[-1] * 1.2])
    ax.axhspan(*delay_band_ms, color=GRID, lw=0, zorder=0)
    ax.text(w[0], delay_band_ms[0] * LABEL_GAP, band_label, fontsize=6, color=MUTED, va="bottom")
    ax.axhline(step_ms, color=MUTED, lw=0.8, ls=(0, (4, 2)))
    step_label_y = max(step_ms, delay_band_ms[1]) * LABEL_GAP
    ax.text(w[1], step_label_y, f"replay step {step_ms:g} ms", fontsize=6, color=MUTED, ha="right", va="bottom")
    ax.plot(w, w * MS_PER_S, color=INK, lw=0.8)
    ax.text(w[1], w[1] * MS_PER_S / LABEL_GAP, "latency = W", fontsize=6, color=INK, ha="right", va="top")
    for i, decoder in enumerate(decoders):
        name, color, marker, line = STYLE[decoder]
        series = rows[rows[stats.DECODER] == decoder].sort_values(stats.WINDOW)
        x = series[stats.WINDOW].to_numpy() * 10 ** ((i - (len(decoders) - 1) / 2) * DODGE_LOG)
        y = series[center].to_numpy()
        ax.errorbar(x, y, yerr=[np.zeros_like(y), series[tail].to_numpy() - y], color=color, marker=marker,
                    ls=line, lw=1.4, ms=5, capsize=2, elinewidth=0.8, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(windows, [f"{v:g}" for v in windows])
    ax.set_yticks(LATENCY_TICKS_MS, [f"{v:g}" for v in LATENCY_TICKS_MS])
    ax.minorticks_off()
    ax.set_xlim(*w)
    ax.set_ylim(LATENCY_TICKS_MS[0], w[1] * MS_PER_S * 1.5)
    ax.set_xlabel("window length W (s)")
    ax.set_title(title, fontsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def figure_2(summary: pd.DataFrame, delay_band_ms: tuple[float, float], band_label: str, step_ms: float, path: str,
             center: str, tail: str, titles: Mapping[str, str], settings: Mapping[str, Any]) -> plt.Figure:
    """Latency of one decision against the window, one panel per thread setting in the order of `titles`."""
    rows = summary[summary["path"] == path]
    threads = [t for t in titles if t in set(rows["thread_setting"])]
    windows = sorted(rows[stats.WINDOW].unique())
    decoders = [d for d in STYLE if d in set(rows[stats.DECODER])]
    fig, axes = plt.subplots(1, len(threads), figsize=(settings["width_in"], settings["height_in"]), sharey=True,
                             squeeze=False)
    for ax, thread in zip(axes[0], threads):
        _latency_panel(ax, rows[rows["thread_setting"] == thread], decoders, windows, delay_band_ms, band_label,
                       step_ms, center, tail, titles[thread])
    axes[0][0].set_ylabel("time per decision (ms)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=len(decoders),
               loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def figure_b(summaries: Mapping[str, pd.DataFrame], delay_band_ms: tuple[float, float], band_label: str,
             step_ms: float, path: str, thread: str, center: str, tail: str, settings: Mapping[str, Any]
             ) -> plt.Figure:
    """One latency panel per dataset (label -> window summary), one thread setting and path."""
    if not summaries:
        raise ValueError("Fig. B needs at least one dataset")
    fig, axes = plt.subplots(1, len(summaries), figsize=(settings["width_in"], settings["height_in"]), sharey=True,
                             squeeze=False)
    decoders: list[str] = []
    for ax, (label, summary) in zip(axes[0], summaries.items()):
        rows = summary[(summary["path"] == path) & (summary["thread_setting"] == thread)]
        if rows.empty:
            raise ValueError(f"{label}: no latency rows for path {path!r} and thread setting {thread!r}")
        windows = sorted(rows[stats.WINDOW].unique())
        decoders = [d for d in STYLE if d in set(rows[stats.DECODER])]
        _latency_panel(ax, rows, decoders, windows, delay_band_ms, band_label, step_ms, center, tail, label)
    axes[0][0].set_ylabel("time per decision (ms)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=len(decoders),
               loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def fixed_stage_styles(stages: Sequence[str], decoder_stage: str) -> dict[str, tuple[str, str]]:
    """Stage -> (grey, hatch) for the stages other than `decoder_stage`."""
    if decoder_stage not in stages:
        raise ValueError(f"{decoder_stage!r} is not one of the stages {list(stages)}")
    fixed = [stage for stage in stages if stage != decoder_stage]
    if len(fixed) > len(STAGE_GREYS):
        raise ValueError(f"at most {len(STAGE_GREYS)} fixed stages can be drawn, got {len(fixed)}")
    return {stage: (grey, hatch) for stage, grey, hatch in zip(fixed, STAGE_GREYS, STAGE_HATCHES)}


def budget_per_window(budget: pd.DataFrame) -> pd.DataFrame:
    """Per window: W, filter band, largest measured p99 sum over decoders, step wait."""
    fixed = ["filter_delay_min_ms", "filter_delay_max_ms", "step_wait_min_ms", "step_wait_max_ms"]
    if (budget[fixed].nunique() != 1).any():
        raise ValueError("the filter band and step wait must be the same for every decoder x window")
    return budget.groupby(stats.WINDOW, as_index=False).agg(window_ms=("window_ms", "first"),
                                                            measured_p99_ms=("measured_p99_ms", "max"),
                                                            **{c: (c, "first") for c in fixed})


def figure_3(budget: pd.DataFrame, stages: Sequence[str], decoder_stage: str, band_label: str,
             bands_ms: Mapping[str, Sequence[float]], settings: Mapping[str, Any]) -> plt.Figure:
    """Delay budget: (a) per window W + filter delay + measured stages + step wait against the reference bands;
    (b) per decoder x window the measured stages (p50) with a whisker to the largest p99 sum."""
    styles = fixed_stage_styles(stages, decoder_stage)
    windows = sorted(budget[stats.WINDOW].unique())
    decoders = [d for d in STYLE if d in set(budget[stats.DECODER])]
    x = np.arange(len(windows))
    fig, (left, right) = plt.subplots(1, 2, figsize=(settings["width_in"], settings["height_in"]))

    per_window = budget_per_window(budget).set_index(stats.WINDOW).loc[windows]
    for name, (low, high) in bands_ms.items():
        left.axhspan(low, high, facecolor=BAND_FILL, edgecolor=MUTED, hatch=BAND_HATCH, lw=0, zorder=0)
        left.text(-BAND_LABEL_MARGIN, (low + high) / 2, f"{name}\nband", fontsize=6, color=MUTED, ha="left",
                  va="center")
    left.set_xlim(-BAND_LABEL_MARGIN - 0.05, x[-1] + 0.5)
    w = per_window["window_ms"].to_numpy(dtype=float)
    f_min, f_max = per_window["filter_delay_min_ms"].iloc[0], per_window["filter_delay_max_ms"].iloc[0]
    measured = per_window["measured_p99_ms"].to_numpy(dtype=float)
    wait_min, wait_max = per_window["step_wait_min_ms"].iloc[0], per_window["step_wait_max_ms"].iloc[0]
    left.bar(x, w, BAR_WIDTH, color=WINDOW_FILL, edgecolor=MUTED, lw=0.6, label="window W (accumulation)")
    left.bar(x, f_max, BAR_WIDTH, bottom=w, color=FILTER_FILL, edgecolor=MUTED, lw=0.6, hatch="///", label=band_label)
    left.hlines(w + f_min, x - BAR_WIDTH / 2, x + BAR_WIDTH / 2, color=INK, lw=0.8)
    left.bar(x, measured, BAR_WIDTH, bottom=w + f_max, color=INK, edgecolor=INK, lw=0.6,
             label=f"measured stages, sum of p99 per window (\u2264 {measured.max():.1f} ms)")
    left.bar(x, wait_max - wait_min, BAR_WIDTH, bottom=w + f_max + measured, fill=False, edgecolor=MUTED, lw=0.8,
             ls=(0, (3, 2)), label=f"step wait {wait_min:g}-{wait_max:g} ms (analytic, apart)")
    tops = w + f_max + measured + (wait_max - wait_min)
    for xi, top in zip(x, tops):
        left.text(xi, top * 1.01, f"{top:.0f}", fontsize=6, color=MUTED, ha="center", va="bottom")
    left.set_ylim(0, tops.max() * BUDGET_HEADROOM)
    left.set_ylabel("delay to the command (ms)")
    left.set_title("(a) delay budget per window", fontsize=8)
    left.legend(frameon=False, fontsize=6, loc="upper left")

    slot = GROUP_WIDTH / len(decoders)
    for i, decoder in enumerate(decoders):
        name, color, _, _ = STYLE[decoder]
        series = budget[budget[stats.DECODER] == decoder].set_index(stats.WINDOW).loc[windows]
        xs = x + (i - (len(decoders) - 1) / 2) * slot
        bottom = np.zeros(len(windows))
        for stage in stages:
            height = series[f"{stage}_p50_ms"].to_numpy(dtype=float)
            if stage == decoder_stage:
                right.bar(xs, height, slot * 0.9, bottom=bottom, color=color, edgecolor="white", lw=0.5,
                          hatch=DECODER_HATCH[decoder], label=name)
            else:
                grey, hatch = styles[stage]
                right.bar(xs, height, slot * 0.9, bottom=bottom, color=grey, edgecolor="white", lw=0.5, hatch=hatch,
                          label=stage.replace("_", " ") if i == 0 else None)
            bottom = bottom + height
        tail = series["measured_p99_ms"].to_numpy(dtype=float)
        right.errorbar(xs, bottom, yerr=[np.zeros_like(tail), tail - bottom], fmt="none", ecolor=INK,
                       elinewidth=0.8, capsize=1.5)
    right.set_ylim(0, budget["measured_p99_ms"].max() * LEGEND_HEADROOM)
    right.set_ylabel("time per decision (ms)")
    right.set_title("(b) measured stages: p50, whisker to the largest sum of p99", fontsize=8)
    right.legend(frameon=False, fontsize=6, loc="upper left", ncol=4)
    for ax in (left, right):
        ax.set_xticks(x, [f"{v:g}" for v in windows])
        ax.set_xlabel("window length W (s)")
        ax.tick_params(axis="x", length=0)
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def save(fig: plt.Figure, stem: str, formats: Sequence[str]) -> None:
    out = resolve_path(stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        # No creation date, so the same results give byte-stable PDFs.
        fig.savefig(out.with_suffix(f".{fmt}"), dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if fmt == "pdf" else None)
        print(f"wrote {out.with_suffix(f'.{fmt}')}")
    plt.close(fig)


def window_figures(config: Mapping[str, Any], seed: int, provenance: Mapping[str, Any]) -> None:
    """Window-curve figures and their summary table from the offline results."""
    settings = config["figures"]
    fixed_epochs = (pd.concat([pd.read_csv(resolve_path(settings["fixed_epochs_results"].format(seed=s)))
                      for s in config["offline"]["seeds"]], ignore_index=True) if "fixed_epochs_results" in settings else None)
    summary = figure_summaries(load_scores(config), fixed_epochs, settings, np.random.default_rng(seed))
    out = resolve_path(settings["summary_output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.assign(**provenance).to_csv(out, index=False)
    print(f"wrote {out}")
    save(figure_1(summary, settings), settings["fig1"], settings["formats"])
    if fixed_epochs is not None:
        save(figure_1b(summary, settings), settings["fig1b"], settings["formats"])


def latency_figure(config: Mapping[str, Any], seed: int) -> None:
    """Latency figure from the latency benchmark's window summary."""
    settings, h3, timing = config["figures"], config["h3"], config["timing"]
    summary = pd.read_csv(resolve_path(h3["outputs"]["window_summary"].format(seed=seed)))
    delay = pd.read_csv(resolve_path(settings["filter_delay"]))
    fig = figure_2(summary, filter_delay_band(delay), filter_band_label(delay), h3["step_ms"], timing["primary_path"],
                   f"median_{h3['ratio_statistic']}", f"max_{h3['tail_statistic']}",
                   thread_titles(timing["thread_settings"], timing["primary_thread_setting"]), settings)
    save(fig, settings["fig2"], settings["formats"])


def budget_figure(config: Mapping[str, Any], seed: int) -> None:
    """Delay-budget figure from the replay budget table."""
    settings, budget = config["figures"], config["budget"]
    table = pd.read_csv(resolve_path(budget["output"].format(seed=seed)))
    delay = pd.read_csv(resolve_path(budget["filter_delay"]))
    fig = figure_3(table, budget["stages"], settings["fig3_decoder_stage"], filter_band_label(delay),
                   budget["reference_bands_ms"], settings)
    save(fig, settings["fig3"], settings["formats"])


def paper_figures(config: Mapping[str, Any], seed: int) -> None:
    """Merged window-curve and latency figures from the per-dataset summaries."""
    settings, lat = config["figures"], config["latency"]
    datasets = config["datasets"]
    curves = {d["label"]: pd.read_csv(resolve_path(d["figure_summary"])) for d in datasets.values()}
    save(figure_a(curves, settings | {"height_in": settings["height_in_a"]}), settings["figA"], settings["formats"])
    latency = {d["label"]: pd.read_csv(resolve_path(d["latency_window_summary"].format(seed=seed)))
               for d in datasets.values()}
    delay = pd.read_csv(resolve_path(settings["filter_delay"]))
    primary = lat["primary_thread_setting"]
    fig = figure_b(latency, filter_delay_band(delay), filter_band_label(delay), lat["step_ms"], lat["path"], primary,
                   lat["center"], lat["tail"], settings | {"height_in": settings["height_in_b"]})
    save(fig, settings["figB"], settings["formats"])


TIME_COURSE = "time_since_cue_s"
# Windows as a grey ramp (short = light) with distinct line styles.
WINDOW_LINES = [(0, (1, 1)), (0, (3, 1)), (0, (6, 2)), (0, (3, 1, 1, 1)), "-"]


def time_course_rows(table: pd.DataFrame) -> pd.DataFrame:
    """The time-course rows of a pseudo-online accuracy table."""
    rows = table[table[TIME_COURSE].notna()]
    if rows.empty:
        raise ValueError("the pseudo-online table has no time-course rows")
    if rows["n_classes"].nunique() != 1:
        raise ValueError("the pseudo-online table mixes class counts")
    return rows


def window_greys(n: int) -> list[str]:
    """n matplotlib grey levels from light to dark."""
    if n < 1:
        raise ValueError("at least one window is needed")
    return [f"{0.7 - 0.7 * i / max(n - 1, 1):.2f}" for i in range(n)]


def figure_s_pseudo_online(courses: Mapping[str, pd.DataFrame], settings: Mapping[str, Any]) -> plt.Figure:
    """Pseudo-online accuracy against time since cue: one row per dataset, one column per decoder, line per window."""
    if not courses:
        raise ValueError("the figure needs at least one dataset")
    decoders = [d for d in STYLE if any(d in set(c[stats.DECODER]) for c in courses.values())]
    fig, axes = plt.subplots(len(courses), len(decoders), figsize=(settings["width_in"], settings["height_in"]),
                             squeeze=False, sharex=True)
    for row, (label, course) in zip(axes, courses.items()):
        windows = sorted(course[stats.WINDOW].unique())
        greys = window_greys(len(windows))
        chance = 1 / course["n_classes"].iloc[0]
        for ax, decoder in zip(row, decoders):
            for window, grey, line in zip(windows, greys, WINDOW_LINES * len(windows)):
                cell = course[(course[stats.DECODER] == decoder) & (course[stats.WINDOW] == window)]
                cell = cell.sort_values(TIME_COURSE)
                ax.plot(cell[TIME_COURSE], cell["accuracy_mean"], color=grey, ls=line, lw=1.2, label=f"W = {window:g} s")
            ax.axhline(chance, color=MUTED, ls="--", lw=0.8)
            ax.set_title(f"{label}: {STYLE[decoder][0]}", fontsize=7)
            ax.grid(True, color=GRID, lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel("accuracy")
    for ax in axes[-1]:
        ax.set_xlabel("time since cue (s)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=len(WINDOW_LINES),
               loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def supplement_figures(config: Mapping[str, Any], seed: int) -> None:
    """Pseudo-online accuracy figure from the per-dataset replay tables."""
    settings = config["figures"]
    courses = {d["label"]: time_course_rows(pd.read_csv(resolve_path(d["pseudo_online"].format(seed=seed))))
               for d in config["datasets"].values() if "pseudo_online" in d}
    save(figure_s_pseudo_online(courses, settings | {"height_in": settings["height_in_s"]}),
         settings["figS_pseudo_online"], settings["formats"])


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "font.family": "DejaVu Sans"})
    if "fig1" in config["figures"]:
        window_figures(config, seed, provenance)
    if "fig2" in config["figures"]:
        latency_figure(config, seed)
    if "fig3" in config["figures"]:
        budget_figure(config, seed)
    if "figA" in config["figures"]:
        paper_figures(config, seed)
    if "figS_pseudo_online" in config["figures"]:
        supplement_figures(config, seed)


if __name__ == "__main__":
    main()
