"""The paper's numbers as LaTeX macros (each with its source file and commit) and the table bodies, from results/.

    uv run python -m mi_latency.scripts.paper_numbers --config configs/paper.yaml --seed 0
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from mi_latency import stats
from mi_latency.cli import load_run
from mi_latency.config import REPO_ROOT, load_config, resolve_path

MACRO_NAME = re.compile(r"^[A-Za-z]+$")
SUPPORTED, REJECTED, MIXED = "supported", "rejected", "mixed"
HYPOTHESES = ("H1", "H2", "H3a", "H3b", "H4")
MULTIPLE_COMMITS = "+"  # joins the commits when one table was written by more than one run


def fmt(value: float, decimals: int) -> str:
    """Fixed decimals; a value that rounds to zero never prints as "-0.000"."""
    text = f"{float(value):.{decimals}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def fmt_p(p: float, decimals: int) -> str:
    """A p-value with `decimals`, or "<" the smallest printable value."""
    floor = 10 ** -decimals
    return f"<{fmt(floor, decimals)}" if p < floor else fmt(p, decimals)


def fmt_window(window_s: float) -> str:
    return f"{window_s:g}"


def config_lookup(config: Mapping[str, Any], key: str) -> Any:
    """The value at a dotted key path such as "windows.lengths_s"."""
    value: Any = config
    for part in key.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise KeyError(f"config key {key!r}: {part!r} not found")
        value = value[part]
    return value


REDUCERS = {"min": min, "max": max, "count": len}
LATEX_SPECIAL = re.compile(r"[\\{}$&#^_%~]")


def protocol_text(value: Any, entry: Mapping[str, Any]) -> str:
    """A config constant as printed: optional `reduce` or `index` for a list, optional `scale`, then `decimals`."""
    is_list = isinstance(value, (list, tuple))
    if "reduce" in entry and "index" in entry:
        raise ValueError("give either reduce or index, not both")
    if "reduce" in entry:
        if entry["reduce"] not in REDUCERS:
            raise ValueError(f"reduce {entry['reduce']!r} is not one of {sorted(REDUCERS)}")
        value = REDUCERS[entry["reduce"]](value)
    elif "index" in entry:
        index = entry["index"]
        if not is_list:
            raise ValueError("index needs a list value")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(value):
            raise ValueError(f"index {index!r} is not a position in a list of {len(value)}")
        value = value[index]
    elif is_list:
        raise ValueError("a list value needs a reduce (min or max) or an index")
    value = float(value) * entry.get("scale", 1)
    return fmt(value, entry["decimals"]) if "decimals" in entry else fmt_window(value)


def protocol_macros(numbers: "Numbers", protocol: Mapping[str, Mapping[str, Any]], commit: str) -> None:
    """Protocol constants read from the configs that ran the experiments."""
    for name, entry in protocol.items():
        value = config_lookup(load_config(resolve_path(entry["config"])), entry["key"])
        numbers.add(macro_name(name), protocol_text(value, entry), f"{entry['config']}:{entry['key']}", commit)


def sysinfo_macros(numbers: "Numbers", sources: Mapping[str, Sequence[str]], sysinfo: Mapping[str, Mapping[str, Any]],
                   seed: int) -> None:
    """Machine and software facts from the results rows; each column must hold a single value across its source.
    Read as text so that a version such as "1.10" is not shortened."""
    for name, entry in sysinfo.items():
        if entry["source"] not in sources:
            raise ValueError(f"{name}: unknown source {entry['source']!r}")
        parts = [read_table(path, seed, dtype=str) for path in sources[entry["source"]]]
        column = entry["column"]
        missing = [path for table, path in parts if column not in table.columns]
        if missing:
            raise ValueError(f"{name}: no column {column!r} in {missing}")
        values = pd.concat([table[column] for table, _ in parts]).dropna().unique()
        if len(values) != 1:
            raise ValueError(f"{name}: column {column!r} holds {len(values)} values, expected one")
        text = fmt(float(values[0]), entry["decimals"]) if "decimals" in entry else str(values[0])
        if LATEX_SPECIAL.search(text):
            raise ValueError(f"{name}: {text!r} contains a LaTeX special character")
        commit = MULTIPLE_COMMITS.join(sorted({source_commit(table) for table, _ in parts}))
        numbers.add(macro_name(name), text, " + ".join(f"{path}:{column}" for _, path in parts), commit)


def macro_name(*parts: str) -> str:
    """Joined parts; LaTeX macro names may contain letters only."""
    name = "".join(parts)
    if not MACRO_NAME.match(name):
        raise ValueError(f"macro name {name!r} must consist of letters only")
    return name


def source_commit(table: pd.DataFrame) -> str:
    if "git_commit" not in table.columns:
        return "unknown"
    return MULTIPLE_COMMITS.join(sorted(table["git_commit"].astype(str).unique()))


def primary_thread(latency: Mapping[str, Any]) -> str:
    primary = latency["primary_thread_setting"]
    if primary not in latency["thread_settings"]:
        raise ValueError(f"primary thread setting {primary!r} is not among {list(latency['thread_settings'])}")
    return primary


def read_table(path: str, seed: int, dtype: Any = None) -> tuple[pd.DataFrame, str]:
    """A results table (`{seed}` filled in) and its repository-relative path."""
    resolved = resolve_path(path.format(seed=seed))
    try:
        relative = str(resolved.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        relative = str(resolved)
    return pd.read_csv(resolved, dtype=dtype), relative


@dataclass
class Numbers:
    """Collected macros in insertion order; each name may be defined once."""
    rows: list[dict[str, Any]] = field(default_factory=list)
    names: set[str] = field(default_factory=set)

    def add(self, name: str, text: str, source: str, commit: str) -> None:
        if name in self.names:
            raise ValueError(f"macro {name!r} is defined twice")
        self.names.add(name)
        self.rows.append({"macro": name, "value": text, "source": source, "source_commit": commit})

    def tex(self, header: str) -> str:
        lines = [f"% {header}", "% Generated by paper_numbers from results/; do not edit, regenerate."]
        lines += [f"\\newcommand{{\\{r['macro']}}}{{{r['value']}}} % source: {r['source']} @ {r['source_commit']}"
                  for r in self.rows]
        return "\n".join(lines) + "\n"


# --- per-dataset readers -------------------------------------------------------------------------------------


def window_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]) -> pd.DataFrame:
    """Mean and bootstrap interval per metric x decoder x window; returns the primary-procedure rows."""
    summary, path = read_table(dataset["figure_summary"], seed)
    commit = source_commit(summary)
    primary = summary[summary["procedure"] == config["procedure"]]
    if primary.empty:
        raise ValueError(f"{path}: no rows of procedure {config['procedure']!r}")
    for metric, m in config["metrics"].items():
        for decoder, d in config["decoders"].items():
            for window in config["windows"]:
                cell = primary[(primary["metric"] == metric) & (primary[stats.DECODER] == decoder)
                               & (primary[stats.WINDOW] == window["s"])]
                if len(cell) != 1:
                    raise ValueError(f"{path}: expected one {metric} row for {decoder} at {window['s']} s, "
                                     f"found {len(cell)}")
                base = macro_name(m["macro"], dataset["macro"], d["macro"], window["macro"])
                row = cell.iloc[0]
                for suffix, column in (("", "mean"), ("Lo", "lower"), ("Hi", "upper")):
                    numbers.add(base + suffix, fmt(row[column], m["decimals"]), path, commit)
    n_subjects = primary["n_subjects"].unique()
    if len(n_subjects) != 1:
        raise ValueError(f"{path}: the number of subjects differs between rows: {sorted(n_subjects)}")
    numbers.add(macro_name("nSubjects", dataset["macro"]), str(int(n_subjects[0])), path, commit)
    return primary


def load_subject_values(dataset: Mapping[str, Any], seed: int, metric: str) -> tuple[pd.DataFrame, str, str]:
    """Per subject x decoder x window value of `metric` (deep decoders averaged over seeds), source and commit."""
    classical, classical_path = read_table(dataset["classical_results"], seed)
    deep_parts = [read_table(dataset["deep_results"], s) for s in dataset["deep_seeds"]]
    deep = pd.concat([part for part, _ in deep_parts], ignore_index=True)
    if overlap := set(classical[stats.DECODER]) & set(deep[stats.DECODER]):
        raise ValueError(f"decoders in both the classical and the deep results: {sorted(overlap)}")
    scores = pd.concat([classical, deep], ignore_index=True)
    source = f"{classical_path} + {dataset['deep_results'].replace('{seed}', '{' + ','.join(map(str, dataset['deep_seeds'])) + '}')}"
    return stats.subject_means(scores, metric), source, source_commit(scores)


def range_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]) -> pd.DataFrame:
    """Per-subject min and max per metric x decoder x window; returns the comparison metric's subject values."""
    kept = None
    for metric, m in config["metrics"].items():
        values, source, commit = load_subject_values(dataset, seed, metric)
        for decoder, d in config["decoders"].items():
            for window in config["windows"]:
                cell = values[(values[stats.DECODER] == decoder) & (values[stats.WINDOW] == window["s"])][metric]
                if cell.empty:
                    raise ValueError(f"{source}: no {metric} values for {decoder} at {window['s']} s")
                base = macro_name(m["macro"], dataset["macro"], d["macro"], window["macro"])
                numbers.add(base + "Min", fmt(cell.min(), m["decimals"]), source, commit)
                numbers.add(base + "Max", fmt(cell.max(), m["decimals"]), source, commit)
        if metric == config["statistics"]["comparison_metric"]:
            kept = values
    if kept is None:
        raise ValueError(f"the comparison metric {config['statistics']['comparison_metric']!r} is not among `metrics`")
    return kept


def window_part(config: Mapping[str, Any], window_s: float) -> str:
    for window in config["windows"]:
        if window["s"] == window_s:
            return window["macro"]
    raise ValueError(f"window {window_s} s is not in the config's window list")


def decoder_part(config: Mapping[str, Any], decoder: str) -> str:
    if decoder not in config["decoders"]:
        raise ValueError(f"decoder {decoder!r} is not in the config's decoder list")
    return config["decoders"][decoder]["macro"]


def statistics_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]
                      ) -> dict[str, pd.DataFrame]:
    """Page (H1), Friedman and Wilcoxon-Holm per window, the H2 bootstrap rows and the H4 best windows."""
    settings, letter = config["statistics"], dataset["macro"]
    pd_ = settings["p_decimals"]
    tables = {}
    for name in ("page", "friedman", "wilcoxon", "h2", "h4"):
        tables[name], _ = read_table(f"{dataset['stats_dir']}/{name}.csv", seed)
    folder = dataset["stats_dir"]

    page, src = tables["page"], f"{folder}/page.csv"
    for _, row in page.iterrows():
        numbers.add(macro_name("pageHolm", letter, decoder_part(config, row[stats.DECODER])),
                    fmt_p(row["p_holm"], pd_), src, source_commit(page))
    numbers.add(macro_name("pageRejected", letter), str(int(page["reject"].sum())), src, source_commit(page))
    numbers.add(macro_name("pageTested", letter), str(len(page)), src, source_commit(page))

    friedman, src = tables["friedman"], f"{folder}/friedman.csv"
    for _, row in friedman.iterrows():
        numbers.add(macro_name("friedmanP", letter, window_part(config, row[stats.WINDOW])),
                    fmt_p(row["p"], pd_), src, source_commit(friedman))

    wilcoxon, src = tables["wilcoxon"], f"{folder}/wilcoxon.csv"
    for _, row in wilcoxon.iterrows():
        base = macro_name(letter, decoder_part(config, row["decoder_a"]), decoder_part(config, row["decoder_b"]),
                          window_part(config, row[stats.WINDOW]))
        numbers.add("holm" + base, fmt_p(row["p_holm"], pd_), src, source_commit(wilcoxon))
        numbers.add("diff" + base, fmt(row["mean_diff"], settings["diff_decimals"]), src, source_commit(wilcoxon))

    h2, src = tables["h2"], f"{folder}/h2.csv"
    for _, row in h2.iterrows():
        base = macro_name("hTwoDiff", letter, window_part(config, row[stats.WINDOW]))
        for suffix, column in (("", "mean_diff"), ("Lo", "ci_lower"), ("Hi", "ci_upper")):
            numbers.add(base + suffix, fmt(row[column] * settings["accuracy_points"], 1), src, source_commit(h2))
    numbers.add(macro_name("hTwoWithin", letter), str(int(h2["within_margin"].sum())), src, source_commit(h2))
    numbers.add(macro_name("hTwoEquivalent", letter), str(int(h2["equivalent"].sum())), src, source_commit(h2))
    numbers.add(macro_name("hTwoWindows", letter), str(len(h2)), src, source_commit(h2))

    h4, src = tables["h4"], f"{folder}/h4.csv"
    for _, row in h4.iterrows():
        part = decoder_part(config, row[stats.DECODER])
        numbers.add(macro_name("hFourBest", letter, part), fmt_window(row["best_window_s"]), src, source_commit(h4))
        numbers.add(macro_name("hFourBestITR", letter, part),
                    fmt(row["best_mean"], config["metrics"]["itr_bits_per_min"]["decimals"]), src, source_commit(h4))
    return tables


def latency_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]
                   ) -> dict[str, pd.DataFrame]:
    """Latency p50/p99 per thread setting x decoder x window, H3 numbers and verdicts, and launch spread."""
    lat, letter = config["latency"], dataset["macro"]
    summary, src = read_table(dataset["latency_window_summary"], seed)
    rows = summary[summary["path"] == lat["path"]]
    if rows.empty:
        raise ValueError(f"{src}: no rows of path {lat['path']!r}")
    for thread, t in lat["thread_settings"].items():
        for decoder, d in config["decoders"].items():
            for window in config["windows"]:
                cell = rows[(rows["thread_setting"] == thread) & (rows[stats.DECODER] == decoder)
                            & (rows[stats.WINDOW] == window["s"])]
                if len(cell) != 1:
                    raise ValueError(f"{src}: expected one {thread} row for {decoder} at {window['s']} s, found {len(cell)}")
                base = macro_name(letter, t["macro"], d["macro"], window["macro"])
                numbers.add("lat" + base, fmt(cell.iloc[0][lat["center"]], lat["decimals"]), src, source_commit(summary))
                numbers.add("latTail" + base, fmt(cell.iloc[0][lat["tail"]], lat["decimals"]), src, source_commit(summary))

    h3a, src_a = read_table(dataset["h3a"], seed)
    h3b, src_b = read_table(dataset["h3b"], seed)
    verdict, src_v = read_table(dataset["h3_verdict"], seed)
    for thread, t in lat["thread_settings"].items():
        a = h3a[h3a["thread_setting"] == thread]
        b = h3b[h3b["thread_setting"] == thread]
        v = verdict[verdict["thread_setting"] == thread]
        if a.empty or b.empty or v.empty:
            raise ValueError(f"no H3 rows for thread setting {thread!r}")
        numbers.add(macro_name("hThreeARatioMin", letter, t["macro"]), fmt(a["median_ratio"].min(), lat["ratio_decimals"]),
                    src_a, source_commit(h3a))
        numbers.add(macro_name("hThreeARatioMax", letter, t["macro"]), fmt(a["median_ratio"].max(), lat["ratio_decimals"]),
                    src_a, source_commit(h3a))
        numbers.add(macro_name("hThreeBTailMax", letter, t["macro"]), fmt(b["max_tail_ms"].max(), lat["decimals"]),
                    src_b, source_commit(h3b))
        numbers.add(macro_name("hThreeBWindowOverTailMin", letter, t["macro"]),
                    fmt(b["min_window_over_tail"].min(), 0), src_b, source_commit(h3b))
        for part, name in (("H3a", "hThreeAOutcome"), ("H3b", "hThreeBOutcome")):
            outcome = v[v["part"] == part]["outcome"]
            if len(outcome) != 1:
                raise ValueError(f"{src_v}: expected one {part} row for {thread!r}, found {len(outcome)}")
            numbers.add(macro_name(name, letter, t["macro"]), str(outcome.iloc[0]), src_v, source_commit(verdict))

    spread, src_s = read_table(dataset["launch_spread"], seed)
    primary = primary_thread(lat)
    cells = spread[(spread["thread_setting"] == primary) & (spread["path"] == lat["path"])]
    if cells.empty:
        raise ValueError(f"{src_s}: no spread rows for {primary!r} / {lat['path']!r}")
    for column, name in (("p50_ms_spread", "spreadPFiftyMax"), ("p99_ms_spread", "spreadPNinetyNineMax")):
        numbers.add(macro_name(name, letter), fmt(cells[column].max() * lat["pct"], lat["spread_pct_decimals"]),
                    src_s, source_commit(spread))
    return {"summary": rows, "verdict": verdict}


DATASET_SPLITS = {"train": "Train", "test": "Test"}   # split value -> macro part


def dataset_count_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int) -> None:
    """Per split: range of trials per subject, total trials and total artifact-marked trials."""
    facts, src = read_table(dataset["dataset_facts"], seed)
    letter, commit = dataset["macro"], source_commit(facts)
    for split, part in DATASET_SPLITS.items():
        rows = facts[facts["split"] == split]
        if rows.empty:
            raise ValueError(f"{src}: no rows with split {split!r}")
        per_subject = rows.groupby("subject")["n_trials"].sum()
        numbers.add(macro_name(split, "TrialsMin", letter), str(int(per_subject.min())), src, commit)
        numbers.add(macro_name(split, "TrialsMax", letter), str(int(per_subject.max())), src, commit)
        numbers.add(macro_name("trials", part, letter), str(int(rows["n_trials"].sum())), src, commit)
        numbers.add(macro_name("artifact", part, letter), str(int(rows["n_artifact_trials"].sum())), src, commit)


def equivalence_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int) -> None:
    """Fast-mode replay vs offline: cells checked and cells that matched exactly."""
    table, src = read_table(dataset["fast_equivalence"], seed)
    letter = dataset["macro"]
    numbers.add(macro_name("fastEquivalenceCells", letter), str(len(table)), src, source_commit(table))
    numbers.add(macro_name("fastEquivalenceEqual", letter), str(int(table["all_equal"].sum())), src, source_commit(table))


def realtime_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int) -> None:
    """Real-time replay over all nights (re-runs included): runs, cells, runs equal to fast mode, dropped samples."""
    parts = [read_table(dataset["realtime_stages"].replace("{night}", str(night)), seed)
             for night in dataset["realtime_nights"]]
    if not parts:
        raise ValueError("realtime_nights is empty")
    stages = pd.concat([table for table, _ in parts], ignore_index=True)
    src = " + ".join(path for _, path in parts)
    letter, commit = dataset["macro"], source_commit(stages)
    cells = stages[["subject", stats.DECODER, stats.WINDOW]].drop_duplicates()
    numbers.add(macro_name("realtimeRuns", letter), str(len(stages)), src, commit)
    numbers.add(macro_name("realtimeCells", letter), str(len(cells)), src, commit)
    numbers.add(macro_name("realtimeRunsEqual", letter), str(int(stages["labels_equal_fast"].astype(bool).sum())), src, commit)
    numbers.add(macro_name("realtimeDropped", letter), str(int(stages["dropped_samples"].sum())), src, commit)


def eog_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]) -> None:
    """EOG confound: per source, ranges of subjects above chance and of mean accuracy; cells where the permutation
    null and the binomial threshold agree; median |corr(EEG, EOG)| before and after regression, if available."""
    e, letter = config["eog"], dataset["macro"]
    check, src = read_table(dataset["eog_check"], seed)
    for source, part in e["sources"].items():
        rows = check[check["source"] == source]
        if rows.empty:
            raise ValueError(f"{src}: no rows of source {source!r}")
        cells = rows.groupby([stats.WINDOW, stats.DECODER])
        above, accuracy = cells["above_chance"].sum(), cells["accuracy"].mean()
        for suffix, agg in (("Min", "min"), ("Max", "max")):
            numbers.add(macro_name("eogAbove", suffix, letter, part), str(int(getattr(above, agg)())), src,
                        source_commit(rows))
            numbers.add(macro_name("eogAccuracy", suffix, letter, part),
                        fmt(getattr(accuracy, agg)(), e["accuracy_decimals"]), src, source_commit(rows))

    null, src = read_table(dataset["eog_permutation_null"], seed)
    alpha = float(config_lookup(load_config(resolve_path(dataset["eog_alpha_config"])), e["alpha_key"]))
    agree = (null["accuracy"] > null["chance_threshold"]) == (null["p_value"] <= alpha)
    numbers.add(macro_name("eogNullCells", letter), str(len(null)), src, source_commit(null))
    numbers.add(macro_name("eogNullAgree", letter), str(int(agree.sum())), src, source_commit(null))

    if "eog_regression" in dataset:
        regression, src = read_table(dataset["eog_regression"], seed)
        band = regression[regression["band"] == e["regression_band"]]
        if band.empty:
            raise ValueError(f"{src}: no rows of band {e['regression_band']!r}")
        for name, column in (("eogCorrBefore", "corr_before"), ("eogCorrAfter", "corr_after")):
            numbers.add(macro_name(name, letter), fmt(band[column].abs().median(), e["corr_decimals"]), src,
                        source_commit(band))


def budget_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]) -> None:
    """Real-time delay budget: filter delay, measured tails, dominance rule, in-loop inference ratio."""
    b, letter = config["budget"], dataset["macro"]
    budget, src = read_table(dataset["budget"], seed)
    commit = source_commit(budget)
    for column in ("filter_delay_min_ms", "filter_delay_max_ms"):
        if budget[column].nunique() != 1:
            raise ValueError(f"{src}: {column} must be the same in every row")
    numbers.add(macro_name("filterDelayMin", letter), fmt(budget["filter_delay_min_ms"].iloc[0], b["ms_decimals"]), src, commit)
    numbers.add(macro_name("filterDelayMax", letter), fmt(budget["filter_delay_max_ms"].iloc[0], b["ms_decimals"]), src, commit)
    numbers.add(macro_name("budgetMeasuredTailMax", letter), fmt(budget["measured_p99_ms"].max(), b["tail_decimals"]), src, commit)
    numbers.add(macro_name("budgetMeasuredCenterMax", letter), fmt(budget["measured_p50_ms"].max(), b["tail_decimals"]), src, commit)
    numbers.add(macro_name("budgetInferenceTailMax", letter), fmt(budget["inference_p99_ms"].max(), b["tail_decimals"]), src, commit)
    for decoder, d in config["decoders"].items():
        for window in config["windows"]:
            cell = budget[(budget[stats.DECODER] == decoder) & (budget[stats.WINDOW] == window["s"])]
            if len(cell) != 1:
                raise ValueError(f"{src}: expected one row for {decoder} at {window['s']} s, found {len(cell)}")
            base = macro_name(letter, d["macro"], window["macro"])
            numbers.add("budgetInference" + base, fmt(cell.iloc[0]["inference_p50_ms"], b["tail_decimals"]), src, commit)
            numbers.add("budgetInferenceTail" + base, fmt(cell.iloc[0]["inference_p99_ms"], b["tail_decimals"]), src, commit)
            numbers.add("budgetTotalTail" + base, fmt(cell.iloc[0]["total_p99_ms"], b["tail_decimals"]), src, commit)
    for suffix, agg in (("Min", "min"), ("Max", "max")):
        numbers.add(macro_name("budgetTotalTail" + suffix, letter), fmt(getattr(budget["total_p99_ms"], agg)(), b["tail_decimals"]),
                    src, commit)

    rule, src = read_table(dataset["budget_rule"], seed)
    numbers.add(macro_name("budgetCells", letter), str(int(rule["n_subjects"].sum())), src, source_commit(rule))
    numbers.add(macro_name("budgetCellsDominated", letter), str(int(rule["n_subjects_dominated"].sum())), src, source_commit(rule))
    numbers.add(macro_name("budgetMarginMin", letter), fmt(rule["margin_min_ms"].min(), b["ms_decimals"]), src, source_commit(rule))

    consistency, src = read_table(dataset["inference_consistency"], seed)
    numbers.add(macro_name("inferenceRatioMin", letter), fmt(consistency["ratio_p50_min"].min(), b["ratio_decimals"]), src,
                source_commit(consistency))
    numbers.add(macro_name("inferenceRatioMax", letter), fmt(consistency["ratio_p50_max"].max(), b["ratio_decimals"]), src,
                source_commit(consistency))
    for suffix, agg in (("Min", "min"), ("Max", "max")):
        numbers.add(macro_name("inferenceRatioMedian" + suffix, letter),
                    fmt(getattr(consistency["ratio_p50_median"], agg)(), b["ratio_decimals"]), src, source_commit(consistency))


# --- hypothesis readings and tables ----------------------------------------------------------------------------


def per_file(pattern: str, placeholder: str, values: Sequence[int], seed: int) -> tuple[pd.DataFrame, str]:
    """The tables of `pattern` for each placeholder value, stacked, and their joined paths."""
    if not values:
        raise ValueError(f"no values for {{{placeholder}}} in {pattern}")
    parts = [read_table(pattern.replace("{" + placeholder + "}", str(v)), seed) for v in values]
    return pd.concat([table for table, _ in parts], ignore_index=True), " + ".join(path for _, path in parts)


def p95_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]) -> None:
    """Largest microbenchmark p95 per thread setting; for real-time replay, the largest end-to-end p95 and worst
    cases over the rows the budget uses (per subject, the night named by `realtime.rows_from_night`)."""
    lat, letter = config["latency"], dataset["macro"]
    cells, src = per_file(dataset["latency_cells"], "launch", dataset["latency_launches"], seed)
    rows = cells[cells["path"] == lat["path"]]
    for thread, t in lat["thread_settings"].items():
        mine = rows[rows["thread_setting"] == thread]
        if mine.empty:
            raise ValueError(f"{src}: no {thread!r} rows of path {lat['path']!r}")
        numbers.add(macro_name("hThreeBPNinetyFiveMax", letter, t["macro"]), fmt(mine["p95_ms"].max(), lat["decimals"]),
                    src, source_commit(mine))
    if "realtime_config" not in dataset:
        return
    # Imported here because replay_budget pulls in torch and MNE.
    from mi_latency.scripts.replay_budget import select_rows

    replay = load_config(resolve_path(dataset["realtime_config"]))["realtime"]
    rows_from_night = {int(s): int(n) for s, n in replay["rows_from_night"].items()}
    tables = {night: read_table(dataset["realtime_stages"].replace("{night}", str(night)), seed)[0]
              for night in sorted(set(rows_from_night.values()))}
    chosen = select_rows(tables, rows_from_night)
    src = " + ".join(dataset["realtime_stages"].replace("{night}", str(n)).format(seed=seed) for n in sorted(tables))
    commit = source_commit(chosen)
    numbers.add(macro_name("budgetTotalPNinetyFiveMax", letter), fmt(chosen["total_p95_ms"].max(), config["budget"]["tail_decimals"]),
                src, commit)
    numbers.add(macro_name("budgetTotalWorst", letter), fmt(chosen["total_max_ms"].max(), config["budget"]["ms_decimals"]),
                src, commit)
    numbers.add(macro_name("budgetBacklog", letter), str(int(chosen["n_backlog"].sum())), src, commit)
    numbers.add(macro_name("budgetBacklogRuns", letter), str(int((chosen["n_backlog"] > 0).sum())), src, commit)
    numbers.add(macro_name("budgetDecisions", letter), str(int(chosen["n_decisions"].sum())), src, commit)
    numbers.add(macro_name("budgetRuns", letter), str(len(chosen)), src, commit)
    if "realtime_stages_raw" in dataset:
        raw_tables = {night: read_table(dataset["realtime_stages_raw"].replace("{night}", str(night)), seed)[0]
                      for night in sorted(tables)}
        raw_src = " + ".join(dataset["realtime_stages_raw"].replace("{night}", str(n)).format(seed=seed)
                             for n in sorted(raw_tables))
        raw = pd.concat([raw_tables[night][raw_tables[night]["subject"] == subject]
                         for subject, night in rows_from_night.items()], ignore_index=True)
        worst_decision_macros(numbers, raw, letter, raw_src, config)


# The four parts chain from t_nominal to t_command_received, so they add up to the end-to-end delay.
WORST_PARTS = {"PushLate": ("t_nominal", "t_pushed"), "Transport": ("t_pushed", "t_pulled"),
               "Processing": ("t_pulled", "t_command_pushed"), "Command": ("t_command_pushed", "t_command_received")}


def worst_decision(raw: pd.DataFrame) -> dict[str, float]:
    """The decision with the largest end-to-end delay split into `WORST_PARTS` (ms), plus inference and total."""
    if raw.empty:
        raise ValueError("no decisions to take the worst of")
    worst = raw.loc[raw["total_ms"].idxmax()]
    parts = {name: (worst[second] - worst[first]) * 1000.0 for name, (first, second) in WORST_PARTS.items()}
    total = (worst["t_command_received"] - worst["t_nominal"]) * 1000.0
    return parts | {"Inference": float(worst["inference_ms"]), "Total": float(total)}


def worst_decision_macros(numbers: Numbers, raw: pd.DataFrame, letter: str, src: str,
                          config: Mapping[str, Any]) -> None:
    budget, commit = config["budget"], source_commit(raw)
    rows = raw.reset_index(drop=True)
    split = worst_decision(rows)
    for name, value in split.items():
        decimals = budget["tail_decimals"] if name in ("Processing", "Inference") else budget["ms_decimals"]
        numbers.add(macro_name("budgetWorst", name, letter), fmt(value, decimals), src, commit)
    numbers.add(macro_name("budgetInferenceMax", letter), fmt(rows["inference_ms"].max(), budget["tail_decimals"]),
                src, commit)


# --- post-hoc readings ---------------------------------------------------------------------------------------


TIME_SINCE_CUE = "time_since_cue_s"


def pseudo_online_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]) -> None:
    """Pseudo-online accuracy (subject mean per time-since-cue bin): per decoder x window the peak and its time,
    the last-bin accuracy, and the accuracy at the peak time of the next longer window."""
    po, letter = config["pseudo_online"], dataset["macro"]
    table, src = read_table(dataset["pseudo_online"], seed)
    means = table[table[stats.SUBJECT].isna()]
    if means.empty:
        raise ValueError(f"{src}: no mean rows (subject left empty)")
    commit, digits = source_commit(means), po["time_decimals"]
    last = round(float(means[TIME_SINCE_CUE].max()), digits)
    numbers.add(macro_name("poEndTime", letter), fmt_window(last), src, commit)
    windows = config["windows"]
    for decoder, d in config["decoders"].items():
        curves = {}
        for window in windows:
            cell = means[(means[stats.DECODER] == decoder) & (means[stats.WINDOW] == window["s"])]
            if cell.empty:
                raise ValueError(f"{src}: no pseudo-online rows for {decoder} at {window['s']} s")
            curve = cell.set_index(TIME_SINCE_CUE)["accuracy_mean"].sort_index()
            curve.index = curve.index.to_series().round(digits).to_numpy()
            if curve.index[-1] != last:
                raise ValueError(f"{src}: {decoder} at {window['s']} s ends at {curve.index[-1]} s, not {last} s")
            curves[window["s"]] = curve
        for i, window in enumerate(windows):
            curve, base = curves[window["s"]], macro_name(letter, d["macro"], window["macro"])
            numbers.add("poPeak" + base, fmt(curve.max(), po["accuracy_decimals"]), src, commit)
            numbers.add("poPeakTime" + base, fmt_window(curve.idxmax()), src, commit)
            numbers.add("poEnd" + base, fmt(curve.loc[last], po["accuracy_decimals"]), src, commit)
            if i + 1 < len(windows):
                at = curves[windows[i + 1]["s"]].idxmax()
                if at not in curve.index:
                    raise ValueError(f"{src}: {decoder} at {window['s']} s has no bin at {at} s")
                numbers.add("poAtNextPeak" + base, fmt(curve.loc[at], po["accuracy_decimals"]), src, commit)


def itr_from_cue(itr_bits_per_min: float, window_s: float, offset_s: float) -> float:
    """ITR rescaled from T = W to T = offset + W (cue to decision); linear, so valid for means and bounds alike."""
    if window_s <= 0 or offset_s < 0:
        raise ValueError(f"window {window_s} s must be positive and offset {offset_s} s non-negative")
    return itr_bits_per_min * window_s / (window_s + offset_s)


def itr_cue_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]) -> None:
    """Mean ITR with T counted from the cue, the best window per decoder and the resulting H4 reading."""
    ic, letter = config["itr_from_cue"], dataset["macro"]
    offset_entry = dataset["window_offset"]
    offset = float(config_lookup(load_config(resolve_path(offset_entry["config"])), offset_entry["key"]))
    summary, src = read_table(dataset["figure_summary"], seed)
    rows = summary[(summary["procedure"] == config["procedure"]) & (summary["metric"] == ic["metric"])]
    commit, best = source_commit(rows), {}
    for decoder, d in config["decoders"].items():
        rates = {}
        for window in config["windows"]:
            cell = rows[(rows[stats.DECODER] == decoder) & (rows[stats.WINDOW] == window["s"])]
            if len(cell) != 1:
                raise ValueError(f"{src}: expected one {ic['metric']} row for {decoder} at {window['s']} s, found {len(cell)}")
            rates[window["s"]] = itr_from_cue(cell.iloc[0]["mean"], window["s"], offset)
            numbers.add(macro_name("itrCue", letter, d["macro"], window["macro"]), fmt(rates[window["s"]], ic["decimals"]),
                        src, commit)
        best[decoder] = max(rates, key=rates.get)
        numbers.add(macro_name("itrCueBest", letter, d["macro"]), fmt_window(best[decoder]), src, commit)
    reading = h4_reading(pd.DataFrame({stats.DECODER: list(best), "best_window_s": list(best.values())}),
                         config["statistics"]["h4_interior_windows_s"])
    interior = sum(w in set(config["statistics"]["h4_interior_windows_s"]) for w in best.values())
    numbers.add(macro_name("itrCueInterior", letter), str(interior), src, commit)
    numbers.add(macro_name("itrCueReading", letter), reading[0], src, commit)


def checkpoint_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]) -> None:
    """Deep training: range of the median kept epoch, runs kept at or before `early_epoch` and their accuracy
    range, and runs whose predictions collapsed onto one class."""
    ck, letter = config["checkpoints"], dataset["macro"]
    table, src = read_table(dataset["checkpoint_summary"], seed)
    early = f"n_kept_epoch_le_{ck['early_epoch']}"
    for column in (early, f"mean_accuracy_kept_epoch_le_{ck['early_epoch']}"):
        if column not in table.columns:
            raise ValueError(f"{src}: no column {column!r} for early_epoch {ck['early_epoch']}")
    for decoder in ck["decoders"]:
        rows = table[table[stats.DECODER] == decoder]
        if rows.empty:
            raise ValueError(f"{src}: no rows for {decoder}")
        part, commit = config["decoders"][decoder]["macro"], source_commit(rows)
        numbers.add(macro_name("ckptMedianMin", letter, part), fmt(rows["kept_epoch_median"].min(), 0), src, commit)
        numbers.add(macro_name("ckptMedianMax", letter, part), fmt(rows["kept_epoch_median"].max(), 0), src, commit)
        numbers.add(macro_name("ckptEarly", letter, part), str(int(rows[early].sum())), src, commit)
        numbers.add(macro_name("ckptRuns", letter, part), str(int(rows["n_runs"].sum())), src, commit)
        numbers.add(macro_name("ckptCollapsed", letter, part), str(int(rows["n_collapsed"].sum())), src, commit)
        early_accuracy = rows[f"mean_accuracy_kept_epoch_le_{ck['early_epoch']}"].dropna()
        if not early_accuracy.empty:
            for suffix, value in (("Min", early_accuracy.min()), ("Max", early_accuracy.max())):
                numbers.add(macro_name("ckptEarlyAcc", suffix, letter, part), fmt(value, ck["accuracy_decimals"]),
                            src, commit)


def exact_wilcoxon_floor(n_pairs: int) -> float:
    """Smallest two-sided p of the exact signed-rank test with `n_pairs` non-zero differences."""
    if n_pairs < 1:
        raise ValueError(f"the signed-rank test needs at least one non-zero difference, got {n_pairs}")
    return 2.0 / 2 ** n_pairs


def wilcoxon_floor_macros(numbers: Numbers, dataset: Mapping[str, Any], seed: int, config: Mapping[str, Any]) -> None:
    """Floor of the exact Wilcoxon p, and that floor times the pairs per window (smallest Holm-adjusted p)."""
    st, letter = config["statistics"], dataset["macro"]
    wil, src = read_table(f"{dataset['stats_dir']}/wilcoxon.csv", seed)
    exact = wil[wil["method"] == "exact"]
    if exact.empty:
        raise ValueError(f"{src}: no rows of the exact test")
    pairs = wil.groupby(stats.WINDOW).size().unique()
    if len(pairs) != 1:
        raise ValueError(f"{src}: the number of pairs differs between windows: {sorted(pairs)}")
    n_max, commit = int(exact["n_nonzero"].max()), source_commit(wil)
    floor = exact_wilcoxon_floor(n_max)
    numbers.add(macro_name("wilcoxonN", letter), str(n_max), src, commit)
    numbers.add(macro_name("wilcoxonPairs", letter), str(int(pairs[0])), src, commit)
    numbers.add(macro_name("wilcoxonFloor", letter), fmt(floor, st["floor_decimals"]), src, commit)
    numbers.add(macro_name("wilcoxonFloorHolm", letter), fmt(min(1.0, floor * int(pairs[0])), st["p_decimals"]), src, commit)


def h1_reading(page: pd.DataFrame) -> tuple[str, str]:
    """H1 holds when Page's test rejects (Holm) for every decoder."""
    rejected, tested = int(page["reject"].sum()), len(page)
    return (SUPPORTED if rejected == tested else REJECTED), f"Page (Holm) rejects for {rejected} of {tested} decoders"


def h2_reading(wilcoxon: pd.DataFrame, h2: pd.DataFrame, pair: Sequence[str],
               labels: Mapping[str, str]) -> tuple[str, str]:
    """H2: the first decoder of `pair` has the higher mean, and the H2 point estimate lies within the margin.
    Supported when both hold at every window, rejected when neither holds anywhere, mixed otherwise."""
    first, second = pair
    forward = wilcoxon[(wilcoxon["decoder_a"] == first) & (wilcoxon["decoder_b"] == second)]
    backward = wilcoxon[(wilcoxon["decoder_a"] == second) & (wilcoxon["decoder_b"] == first)]
    diffs = pd.concat([forward["mean_diff"], -backward["mean_diff"]])
    rejects = pd.concat([forward["reject"], backward["reject"]])
    if diffs.empty:
        raise ValueError(f"no Wilcoxon rows for the pair {first} / {second}")
    higher, windows = int((diffs > 0).sum()), len(diffs)
    significant = int((rejects & (diffs > 0)).sum())
    within, equivalent, tested = int(h2["within_margin"].sum()), int(h2["equivalent"].sum()), len(h2)
    if higher == windows and within == tested:
        verdict = SUPPORTED
    elif higher == 0 and within == 0:
        verdict = REJECTED
    else:
        verdict = MIXED
    text = (f"{labels[first]} above {labels[second]} at {higher} of {windows} windows "
            f"({significant} after Holm); within the margin at {within} of {tested} windows, equivalent at {equivalent}")
    return verdict, text


def h3_reading(verdict: pd.DataFrame, part: str, thread: str) -> tuple[str, str]:
    """The outcome recorded by `latency_h3` for the given thread setting."""
    rows = verdict[(verdict["part"] == part) & (verdict["thread_setting"] == thread)]
    if len(rows) != 1:
        raise ValueError(f"expected one {part} verdict row for {thread!r}, found {len(rows)}")
    outcome = str(rows.iloc[0]["outcome"])
    launches = [c for c in rows.columns if c.startswith("holds_launch")]
    held = int(rows.iloc[0][launches].astype(bool).sum())
    return (SUPPORTED if outcome == "supported" else REJECTED), f"holds in {held} of {len(launches)} launches"


def h4_reading(h4: pd.DataFrame, interior_windows_s: Iterable[float]) -> tuple[str, str]:
    """H4 holds when every decoder's best mean ITR lies at an interior window."""
    interior = set(float(w) for w in interior_windows_s)
    inside = int(h4["best_window_s"].isin(interior).sum())
    best = ", ".join(f"{w:g}" for w in h4["best_window_s"])
    verdict = SUPPORTED if inside == len(h4) else REJECTED if inside == 0 else MIXED
    return verdict, f"best mean ITR at {best} s per decoder; {inside} of {len(h4)} interior"


def hypothesis_rows(readings: Mapping[str, Mapping[str, tuple[str, str]]], labels: Sequence[str]) -> list[str]:
    """One booktabs row per hypothesis: name, then verdict and reading per dataset (labels in paper order)."""
    rows = []
    for hypothesis in HYPOTHESES:
        cells = []
        for label in labels:
            verdict, text = readings[label].get(hypothesis, ("--", "not measured on this dataset"))
            cells.append(f"{verdict} ({text})")
        rows.append(f"{hypothesis} & " + " & ".join(cells) + r" \\")
    return rows


def interval(row: pd.Series, decimals: int) -> str:
    return f"{fmt(row['mean'], decimals)} [{fmt(row['lower'], decimals)}, {fmt(row['upper'], decimals)}]"


def kappa_table(primary: Mapping[str, pd.DataFrame], values: Mapping[str, pd.DataFrame], config: Mapping[str, Any]
                ) -> list[str]:
    """Rows: dataset, decoder, mean [interval] per table window, per-subject range at `range_window_s`."""
    settings, metric = config["tables"]["kappa"], config["statistics"]["comparison_metric"]
    decimals = config["metrics"][metric]["decimals"]
    rows = []
    for i, (name, dataset) in enumerate(config["datasets"].items()):
        if i:
            rows.append(r"\midrule")
        summary = primary[name]
        for decoder, d in config["decoders"].items():
            cells = []
            for window_s in settings["windows_s"]:
                cell = summary[(summary["metric"] == metric) & (summary[stats.DECODER] == decoder)
                               & (summary[stats.WINDOW] == window_s)]
                if len(cell) != 1:
                    raise ValueError(f"{name}: no {metric} summary for {decoder} at {window_s} s")
                cells.append(interval(cell.iloc[0], decimals))
            subject = values[name][(values[name][stats.DECODER] == decoder)
                                   & (values[name][stats.WINDOW] == settings["range_window_s"])][metric]
            if subject.empty:
                raise ValueError(f"{name}: no subject values for {decoder} at {settings['range_window_s']} s")
            cells.append(f"{fmt(subject.min(), decimals)}--{fmt(subject.max(), decimals)}")
            rows.append(f"{dataset['label']} & {d['label']} & " + " & ".join(cells) + r" \\")
    return rows


def latency_table(summaries: Mapping[str, pd.DataFrame], config: Mapping[str, Any]) -> list[str]:
    """Rows: decoder, then p50 / p99 of the primary thread setting per dataset and table window."""
    lat, settings = config["latency"], config["tables"]["latency"]
    primary = primary_thread(lat)
    rows = []
    for decoder, d in config["decoders"].items():
        cells = []
        for name in config["datasets"]:
            rows_ = summaries[name]
            for window_s in settings["windows_s"]:
                cell = rows_[(rows_["thread_setting"] == primary) & (rows_[stats.DECODER] == decoder)
                             & (rows_[stats.WINDOW] == window_s)]
                if len(cell) != 1:
                    raise ValueError(f"{name}: no latency summary for {decoder} at {window_s} s")
                cells.append(f"{fmt(cell.iloc[0][lat['center']], lat['decimals'])} / "
                             f"{fmt(cell.iloc[0][lat['tail']], lat['decimals'])}")
        rows.append(f"{d['label']} & " + " & ".join(cells) + r" \\")
    return rows


def write_lines(path: str, header: str, lines: Sequence[str]) -> None:
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"% {header}\n% Generated by paper_numbers from results/; do not edit, regenerate.\n"
                   + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    numbers = Numbers()
    primary, values, latency, readings = {}, {}, {}, {}
    thread = primary_thread(config["latency"])
    protocol_macros(numbers, config.get("protocol", {}), provenance["git_commit"])
    sysinfo_macros(numbers, config.get("sysinfo_sources", {}), config.get("sysinfo", {}), seed)
    for name, dataset in config["datasets"].items():
        primary[name] = window_macros(numbers, dataset, seed, config)
        values[name] = range_macros(numbers, dataset, seed, config)
        dataset_count_macros(numbers, dataset, seed)
        tables = statistics_macros(numbers, dataset, seed, config)
        lat = latency_macros(numbers, dataset, seed, config)
        latency[name] = lat["summary"]
        equivalence_macros(numbers, dataset, seed)
        if "budget" in dataset:
            budget_macros(numbers, dataset, seed, config)
        if "realtime_stages" in dataset:
            realtime_macros(numbers, dataset, seed)
        if "latency_cells" in dataset:
            p95_macros(numbers, dataset, seed, config)
        if "pseudo_online" in dataset:
            pseudo_online_macros(numbers, dataset, seed, config)
        if "window_offset" in dataset:
            itr_cue_macros(numbers, dataset, seed, config)
        if "checkpoint_summary" in dataset:
            checkpoint_macros(numbers, dataset, seed, config)
        wilcoxon_floor_macros(numbers, dataset, seed, config)
        eog_macros(numbers, dataset, seed, config)
        readings[dataset["label"]] = {
            "H1": h1_reading(tables["page"]),
            "H2": h2_reading(tables["wilcoxon"], tables["h2"], config["statistics"]["h2_pair"],
                             {name: d["label"] for name, d in config["decoders"].items()}),
            "H3a": h3_reading(lat["verdict"], "H3a", thread),
            "H3b": h3_reading(lat["verdict"], "H3b", thread),
            "H4": h4_reading(tables["h4"], config["statistics"]["h4_interior_windows_s"]),
        }
    header = f"config {provenance['config']}, seed {seed}, code commit {provenance['git_commit']}"
    out = resolve_path(config["outputs"]["numbers_tex"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(numbers.tex(header), encoding="utf-8")
    print(f"wrote {out} ({len(numbers.rows)} macros)")
    pd.DataFrame(numbers.rows).assign(**provenance).to_csv(resolve_path(config["outputs"]["numbers_csv"]), index=False)
    print(f"wrote {resolve_path(config['outputs']['numbers_csv'])}")
    labels = [d["label"] for d in config["datasets"].values()]
    write_lines(config["tables"]["kappa"]["output"], header, kappa_table(primary, values, config))
    write_lines(config["tables"]["latency"]["output"], header, latency_table(latency, config))
    write_lines(config["tables"]["hypotheses"]["output"], header, hypothesis_rows(readings, labels))


if __name__ == "__main__":
    main()
