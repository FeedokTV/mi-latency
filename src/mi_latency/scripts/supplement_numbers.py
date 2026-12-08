"""The supplement's LaTeX macros and table bodies from results/, in the form of `paper_numbers` (macros prefixed `sup`).

    uv run python -m mi_latency.scripts.supplement_numbers --config configs/paper.yaml --seed 0
"""

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from mi_latency import stats
from mi_latency.cli import load_run
from mi_latency.config import load_config, resolve_path
from mi_latency.scripts.paper_numbers import (Numbers, config_lookup, fmt, load_subject_values, macro_name,
                                              read_table, source_commit, write_lines)

PREFIX = "sup"
KAPPA = "kappa"
ARTIFACT_FREE_KAPPA = "artifact_free_kappa"


# --- helpers ----------------------------------------------------------------------------------------------------


def window_values(config: Mapping[str, Any]) -> list[float]:
    return [w["s"] for w in config["windows"]]


def one(rows: pd.DataFrame, what: str) -> pd.Series:
    if len(rows) != 1:
        raise ValueError(f"expected one row for {what}, found {len(rows)}")
    return rows.iloc[0]


def cell_mean(values: pd.DataFrame, decoder: str, window_s: float, column: str) -> float:
    """Mean over subjects of `column` for one decoder x window."""
    cell = values[(values[stats.DECODER] == decoder) & (values[stats.WINDOW] == window_s)][column]
    if cell.empty:
        raise ValueError(f"no {column} values for {decoder} at {window_s} s")
    return float(cell.mean())


def scores_of(dataset: Mapping[str, Any], seed: int, deep_key: str = "deep_results") -> pd.DataFrame:
    """All offline rows of a dataset: classical plus deep of every seed."""
    classical, _ = read_table(dataset["classical_results"], seed)
    deep = pd.concat([read_table(dataset[deep_key], s)[0] for s in dataset["deep_seeds"]], ignore_index=True)
    return pd.concat([classical, deep], ignore_index=True)


# --- S1: per-subject kappa ----------------------------------------------------------------------------------------


def per_subject_rows(values: pd.DataFrame, config: Mapping[str, Any], decimals: int) -> list[str]:
    """Rows: decoder, window, then the kappa of every subject."""
    subjects = sorted(values[stats.SUBJECT].unique())
    rows = []
    for i, (decoder, d) in enumerate(config["decoders"].items()):
        if i:
            rows.append(r"\midrule")
        for window_s in window_values(config):
            cell = values[(values[stats.DECODER] == decoder) & (values[stats.WINDOW] == window_s)]
            by_subject = cell.set_index(stats.SUBJECT)[KAPPA]
            if sorted(by_subject.index) != subjects:
                raise ValueError(f"{decoder} at {window_s} s lacks subjects {set(subjects) - set(by_subject.index)}")
            cells = [fmt(by_subject[s], decimals) for s in subjects]
            rows.append(f"{d['label']} & {window_s:g} & " + " & ".join(cells) + r" \\")
    return rows


# --- S2: training procedures --------------------------------------------------------------------------------------


def procedure_rows(summary: pd.DataFrame, bug_values: pd.DataFrame, config: Mapping[str, Any],
                   labels: Mapping[str, str], decimals: int) -> list[str]:
    """Mean kappa per window: deep decoders under the reported and post-hoc procedures (plus the default-learning-rate
    runs for `bug_decoders`), then the classical reference rows."""
    procedures = labels["procedures"]
    rows = []
    for decoder in config["supplement"]["procedure_table"]["deep_decoders"]:
        name = config["decoders"][decoder]["label"]
        for procedure in (procedures["reported"], procedures["post_hoc"]):
            cells = [fmt(one(summary[(summary["procedure"] == procedure) & (summary["metric"] == KAPPA)
                                     & (summary[stats.DECODER] == decoder) & (summary[stats.WINDOW] == w)],
                             f"{procedure} {decoder} {w} s")["mean"], decimals) for w in window_values(config)]
            rows.append(f"{name} & {labels['rows'][procedure]} & " + " & ".join(cells) + r" \\")
        if decoder in config["supplement"]["procedure_table"]["bug_decoders"]:
            cells = [fmt(cell_mean(bug_values, decoder, w, KAPPA), decimals) for w in window_values(config)]
            rows.append(f"{name} & {labels['rows']['bug']} & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    for decoder in config["supplement"]["procedure_table"]["reference_decoders"]:
        cells = [fmt(one(summary[(summary["procedure"] == procedures["reported"]) & (summary["metric"] == KAPPA)
                                 & (summary[stats.DECODER] == decoder) & (summary[stats.WINDOW] == w)],
                         f"reference {decoder} {w} s")["mean"], decimals) for w in window_values(config)]
        rows.append(f"{config['decoders'][decoder]['label']} & {labels['rows'][procedures['reported']]} & "
                    + " & ".join(cells) + r" \\")
    return rows


def rejection_macros(numbers: Numbers, wilcoxon: pd.DataFrame, path: str, name: str,
                     pair: Sequence[str]) -> None:
    """Holm rejections over all pairs and windows, and those of one pair (either order)."""
    commit = source_commit(wilcoxon)
    is_pair = (((wilcoxon["decoder_a"] == pair[0]) & (wilcoxon["decoder_b"] == pair[1]))
               | ((wilcoxon["decoder_a"] == pair[1]) & (wilcoxon["decoder_b"] == pair[0])))
    if not is_pair.any():
        raise ValueError(f"{path}: no rows for the pair {list(pair)}")
    numbers.add(macro_name(PREFIX, name, "Rejections"), str(int(wilcoxon["reject"].sum())), path, commit)
    numbers.add(macro_name(PREFIX, name, "Tests"), str(len(wilcoxon)), path, commit)
    numbers.add(macro_name(PREFIX, name, "PairRejections"), str(int(wilcoxon.loc[is_pair, "reject"].sum())), path,
                commit)


# --- S3: artifact-free trials --------------------------------------------------------------------------------------


def artifact_free_values(scores: pd.DataFrame) -> pd.DataFrame:
    """Per subject x decoder x window: artifact-free kappa minus all-trial kappa (seed means first)."""
    all_trials = stats.subject_means(scores, KAPPA)
    clean = stats.subject_means(scores, ARTIFACT_FREE_KAPPA)
    merged = all_trials.merge(clean, on=[stats.SUBJECT, stats.DECODER, stats.WINDOW], validate="one_to_one")
    return merged.assign(difference=merged[ARTIFACT_FREE_KAPPA] - merged[KAPPA])


def difference_rows(blocks: Mapping[str, pd.DataFrame], config: Mapping[str, Any], decimals: int) -> list[str]:
    """Rows: block label, decoder, mean `difference` at every window."""
    rows = []
    for i, (label, values) in enumerate(blocks.items()):
        if i:
            rows.append(r"\midrule")
        for decoder, d in config["decoders"].items():
            if decoder not in set(values[stats.DECODER]):
                continue
            cells = [fmt(cell_mean(values, decoder, w, "difference"), decimals) for w in window_values(config)]
            rows.append(f"{label} & {d['label']} & " + " & ".join(cells) + r" \\")
    return rows


# --- S4: real-time nights ------------------------------------------------------------------------------------------


def subject_ranges(subjects: Sequence[int]) -> str:
    """Subject numbers with runs of three or more joined ("1--5, 8, 9"); "--" for none."""
    if not subjects:
        return "--"
    runs: list[list[int]] = []
    for subject in sorted(set(subjects)):
        if runs and subject == runs[-1][1] + 1:
            runs[-1][1] = subject
        else:
            runs.append([subject, subject])
    parts = []
    for first, last in runs:
        if last - first >= 2:
            parts.append(f"{first}--{last}")
        else:
            parts.extend(str(s) for s in range(first, last + 1))
    return ", ".join(parts)


def night_rows(nights: Mapping[int, pd.DataFrame], rows_from_night: Mapping[int, int], settings: Mapping[str, Any]
               ) -> list[str]:
    """Rows per night: subjects run, subjects the budget uses, lowest CPU performance, runs off mains power,
    backlog ticks, runs equal to fast mode."""
    ac_columns, perf_column = settings["ac_columns"], settings["perf_column"]
    rows = []
    for night, table in sorted(nights.items()):
        subjects = sorted(int(s) for s in table[stats.SUBJECT].unique())
        used = [s for s in subjects if rows_from_night.get(s) == night]
        off_ac = int((~table[ac_columns].astype(bool)).any(axis=1).sum())
        cells = [subject_ranges(subjects), subject_ranges(used),
                 fmt(table[perf_column].min(), settings["perf_decimals"]), str(off_ac),
                 str(int(table["n_backlog"].sum())), f"{int(table['labels_equal_fast'].sum())} / {len(table)}"]
        rows.append(f"{night} & " + " & ".join(cells) + r" \\")
    return rows


# --- S5: call pacing -----------------------------------------------------------------------------------------------


def pacing_rows(pacing: pd.DataFrame, config: Mapping[str, Any], conditions: Sequence[str], column: str,
                decimals: int) -> list[str]:
    rows = []
    for decoder, d in config["decoders"].items():
        for window_s in sorted(pacing[pacing[stats.DECODER] == decoder][stats.WINDOW].unique()):
            cells = [fmt(one(pacing[(pacing[stats.DECODER] == decoder) & (pacing[stats.WINDOW] == window_s)
                                    & (pacing["condition"] == c)], f"{decoder} {window_s} s {c}")[column],
                         decimals) for c in conditions]
            rows.append(f"{d['label']} & {window_s:g} & " + " & ".join(cells) + r" \\")
    if not rows:
        raise ValueError("the call-pacing table has no rows for the configured decoders")
    return rows


# --- S6: EOG regression sensitivity --------------------------------------------------------------------------------


def regression_values(main: pd.DataFrame, corrected: pd.DataFrame) -> pd.DataFrame:
    """Per subject x decoder x window: corrected minus main kappa, on the cells both runs have."""
    keys = [stats.SUBJECT, stats.DECODER, stats.WINDOW]
    merged = main[keys + [KAPPA]].merge(corrected[keys + [KAPPA]], on=keys, suffixes=("_main", "_corrected"),
                                        validate="one_to_one")
    if merged.empty:
        raise ValueError("the main and the EOG-corrected runs share no cells")
    return merged.assign(difference=merged[f"{KAPPA}_corrected"] - merged[f"{KAPPA}_main"])


def seed_spread(deep: pd.DataFrame) -> pd.DataFrame:
    """Per subject x decoder x window: standard deviation of kappa over seeds."""
    counts = deep.groupby([stats.SUBJECT, stats.DECODER, stats.WINDOW])["seed"].nunique()
    if (counts < 2).any():
        raise ValueError("a seed spread needs at least two seeds in every cell")
    return (deep.groupby([stats.SUBJECT, stats.DECODER, stats.WINDOW], as_index=False)[KAPPA].std()
            .rename(columns={KAPPA: "difference"}))


def rankings_kept(main: pd.DataFrame, corrected: pd.DataFrame) -> tuple[int, int]:
    """(windows where the decoder order by mean kappa is unchanged, decoders whose best-ITR window is unchanged)."""
    def order(scores: pd.DataFrame, window_s: float) -> list[str]:
        cell = scores[scores[stats.WINDOW] == window_s].groupby(stats.DECODER)[KAPPA].mean()
        return list(cell.sort_values(ascending=False, kind="stable").index)

    def best_window(scores: pd.DataFrame, decoder: str) -> float:
        return float(scores[scores[stats.DECODER] == decoder].groupby(stats.WINDOW)["itr_bits_per_min"].mean()
                     .idxmax())

    if set(main[stats.DECODER]) != set(corrected[stats.DECODER]):
        raise ValueError("the main and the corrected runs hold different decoders")
    windows = sorted(main[stats.WINDOW].unique())
    kept_windows = sum(order(main, w) == order(corrected, w) for w in windows)
    kept_decoders = sum(best_window(main, d) == best_window(corrected, d) for d in sorted(set(main[stats.DECODER])))
    return kept_windows, kept_decoders


# --- main ----------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    sup = config["supplement"]
    numbers = Numbers()
    header = f"config {provenance['config']}, seed {seed}, code commit {provenance['git_commit']}"
    decimals = config["metrics"][KAPPA]["decimals"]
    diff_decimals = config["statistics"]["diff_decimals"]
    artifact_blocks = {}
    for name, dataset in config["datasets"].items():
        letter = dataset["macro"]
        values, _, _ = load_subject_values(dataset, seed, KAPPA)
        write_lines(sup["per_subject"]["output"].format(dataset=letter), header,
                    per_subject_rows(values, config, decimals))
        artifact_blocks[dataset["label"]] = artifact_free_values(scores_of(dataset, seed))
        refit, path = read_table(sup["refit"][name], seed)
        commit = source_commit(refit)
        numbers.add(macro_name(PREFIX, "RefitEqual", letter), str(int(refit["all_equal"].sum())), path, commit)
        numbers.add(macro_name(PREFIX, "RefitCells", letter), str(len(refit)), path, commit)
        numbers.add(macro_name(PREFIX, "RefitDirty", letter),
                    sup["refit_dirty_words"][str(bool(refit["git_dirty"].astype(bool).any())).lower()], path, commit)
    write_lines(sup["artifact_free"]["output"], header, difference_rows(artifact_blocks, config, diff_decimals))

    proc = sup["procedure_table"]
    summary, _ = read_table(proc["figure_summary"], seed)
    bug_deep = pd.concat([read_table(proc["bug_deep_results"], s)[0] for s in proc["deep_seeds"]], ignore_index=True)
    write_lines(proc["output"], header,
                procedure_rows(summary, stats.subject_means(bug_deep, KAPPA), config, proc["labels"], decimals))
    for key, path_ in proc["wilcoxon"].items():
        table, path = read_table(path_, seed)
        table = table[table["metric"] == KAPPA]
        rejection_macros(numbers, table, path, key, proc["pair"])

    realtime = sup["nights"]
    nights = {n: read_table(realtime["stages"].format(seed=seed, night=n), seed)[0] for n in realtime["nights"]}
    rows_from_night = {int(k): int(v) for k, v in
                       config_lookup(load_config(realtime["config"]), realtime["rows_key"]).items()}
    write_lines(realtime["output"], header, night_rows(nights, rows_from_night, realtime))

    pacing_settings = sup["call_pacing"]
    pacing, _ = read_table(pacing_settings["results"], seed)
    write_lines(pacing_settings["output"], header,
                pacing_rows(pacing, config, pacing_settings["conditions"], pacing_settings["column"],
                            pacing_settings["decimals"]))

    eog = sup["eog_regression"]
    classical_main, _ = read_table(eog["classical_main"], seed)
    classical_corrected, _ = read_table(eog["classical_corrected"], seed)
    deep_main, _ = read_table(eog["deep_main"], eog["seed"])
    deep_corrected, _ = read_table(eog["deep_corrected"], eog["seed"])
    deep_all = pd.concat([read_table(eog["deep_seeds_pattern"], s)[0] for s in eog["deep_seeds"]],
                         ignore_index=True)
    blocks = {eog["labels"]["difference"]: pd.concat([regression_values(classical_main, classical_corrected),
                                                       regression_values(deep_main, deep_corrected)],
                                                      ignore_index=True),
              eog["labels"]["spread"]: seed_spread(deep_all)}
    write_lines(eog["output"], header, difference_rows(blocks, config, diff_decimals))
    main_run = pd.concat([classical_main, deep_main], ignore_index=True)
    corrected_run = pd.concat([classical_corrected, deep_corrected], ignore_index=True)
    kept_windows, kept_decoders = rankings_kept(main_run, corrected_run)
    source = f"{eog['classical_corrected']} + {eog['deep_corrected'].format(seed=eog['seed'])} vs main"
    commit = source_commit(corrected_run)
    numbers.add(macro_name(PREFIX, "EogOrderKept"), str(kept_windows), source, commit)
    numbers.add(macro_name(PREFIX, "EogWindows"), str(main_run[stats.WINDOW].nunique()), source, commit)
    numbers.add(macro_name(PREFIX, "EogBestKept"), str(kept_decoders), source, commit)
    numbers.add(macro_name(PREFIX, "EogDecoders"), str(main_run[stats.DECODER].nunique()), source, commit)

    out = resolve_path(sup["numbers_tex"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(numbers.tex(header), encoding="utf-8")
    print(f"wrote {out} ({len(numbers.rows)} macros)")


if __name__ == "__main__":
    main()
