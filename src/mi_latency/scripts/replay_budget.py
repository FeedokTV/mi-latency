"""Delay budget of the real-time replay (does the window dominate the measured stages?) and the replay's inference
stage against the latency benchmark, from the real-time night rows. Nothing is timed here.

    uv run python -m mi_latency.scripts.replay_budget --config configs/replay_2a.yaml --seed 0
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.replay.process import MS_PER_S
from mi_latency.replay.realtime import CELL_KEYS
from mi_latency.scripts.make_figures import filter_delay_band
from mi_latency.scripts.run_latency import refuse_existing, write_table
from mi_latency.scripts.run_replay import check_seed, realtime_outputs

GROUP_KEYS = ("decoder", "window_s")
MODEL_KEYS = ("subject", "decoder", "window_s")
NIGHT = "night"
PERF = "cpu_perf_pinned_pct"


def final_nights(nights: Mapping[int, Sequence[int]]) -> dict[int, int]:
    """Subject -> the last night (by number) that lists it."""
    return {subject: night for night in sorted(nights) for subject in nights[night]}


def select_rows(tables: Mapping[int, pd.DataFrame], rows_from_night: Mapping[int, int]) -> pd.DataFrame:
    """Each subject's rows from its night in `rows_from_night`; every subject must have the same cells, once each."""
    parts = []
    for subject, night in rows_from_night.items():
        if night not in tables:
            raise ValueError(f"subject {subject}: night {night} has no rows")
        mine = tables[night][tables[night]["subject"] == subject]
        if mine.empty:
            raise ValueError(f"subject {subject}: no rows in night {night}")
        parts.append(mine.assign(**{NIGHT: night}))
    rows = pd.concat(parts, ignore_index=True)
    if (dup := rows.duplicated(list(CELL_KEYS))).any():
        raise ValueError(f"{int(dup.sum())} duplicated cells after selecting the nights")
    keys = [k for k in CELL_KEYS if k != "subject"]
    cells = {s: frozenset(g[keys].itertuples(index=False)) for s, g in rows.groupby("subject")}
    if len(set(cells.values())) > 1:
        raise ValueError("the subjects do not have the same cells")
    return rows.sort_values(list(CELL_KEYS)).reset_index(drop=True)


def night_rows(config: Mapping[str, Any], seed: int) -> pd.DataFrame:
    """The real-time rows of every subject from `realtime.rows_from_night`, which must name the last night listing
    each subject (a re-run supersedes the cells it repeats)."""
    realtime = config["realtime"]
    rows_from_night = {int(s): int(n) for s, n in realtime["rows_from_night"].items()}
    for subject, night in rows_from_night.items():
        if subject not in realtime["nights"].get(night, ()):
            raise ValueError(f"subject {subject} was not replayed in night {night}")
    if rows_from_night != final_nights(realtime["nights"]):
        raise ValueError("rows_from_night must name, for every subject, the last night that lists it")
    tables = {night: pd.read_csv(realtime_outputs(config, seed, night)["output"])
              for night in sorted(set(rows_from_night.values()))}
    return select_rows(tables, rows_from_night)


# --- budget -----------------------------------------------------------------------------------------------------------

def cell_budget(rows: pd.DataFrame, stages: Sequence[str], total: str, allowance_ms: float) -> pd.DataFrame:
    """Per cell: each stage's p50 and p99, the sum of the p99s, the margin W - (sum + allowance) and whether the
    window dominates (margin >= 0)."""
    if total in stages:
        raise ValueError(f"the total stage {total!r} must not be among the summed stages")
    columns = [f"{s}_p{q}_ms" for s in (*stages, total) for q in (50, 99)]
    if missing := set(columns) - set(rows.columns):
        raise ValueError(f"stage columns missing from the rows: {sorted(missing)}")
    cells = rows[[*CELL_KEYS, NIGHT, *columns]].copy()
    cells["measured_p50_ms"] = sum(cells[f"{s}_p50_ms"] for s in stages)
    cells["measured_p99_ms"] = sum(cells[f"{s}_p99_ms"] for s in stages)
    cells["window_ms"] = cells["window_s"] * MS_PER_S
    cells["allowance_ms"] = allowance_ms
    cells["margin_ms"] = cells["window_ms"] - cells["measured_p99_ms"] - allowance_ms
    cells["window_dominates"] = cells["margin_ms"] >= 0
    return cells


def budget_table(cells: pd.DataFrame, stages: Sequence[str], total: str, filter_band_ms: tuple[float, float],
                 step_wait_ms: Sequence[float]) -> pd.DataFrame:
    """Per decoder x window: each stage's p50 (median over subjects) and p99 (largest), the measured sums, the
    margin's median and range, and whether the window dominates for every subject."""
    out = []
    for (decoder, window), g in cells.groupby(list(GROUP_KEYS), sort=True):
        row: dict[str, Any] = {"decoder": decoder, "window_s": window, "n_subjects": g["subject"].nunique(),
                               "nights": ",".join(str(n) for n in sorted(g[NIGHT].unique())),
                               "window_ms": float(window) * MS_PER_S,
                               "filter_delay_min_ms": filter_band_ms[0], "filter_delay_max_ms": filter_band_ms[1],
                               "allowance_ms": float(g["allowance_ms"].iloc[0]),
                               "step_wait_min_ms": step_wait_ms[0], "step_wait_max_ms": step_wait_ms[1]}
        for stage in (*stages, total):
            row[f"{stage}_p50_ms"] = float(g[f"{stage}_p50_ms"].median())
            row[f"{stage}_p99_ms"] = float(g[f"{stage}_p99_ms"].max())
        row["measured_p50_ms"] = float(sum(row[f"{s}_p50_ms"] for s in stages))  # sum of the stage medians
        row["measured_p99_ms"] = float(g["measured_p99_ms"].max())                # largest per-cell sum
        row |= {"margin_median_ms": float(g["margin_ms"].median()), "margin_min_ms": float(g["margin_ms"].min()),
                "margin_max_ms": float(g["margin_ms"].max()), "window_dominates": bool(g["window_dominates"].all())}
        out.append(row)
    return pd.DataFrame(out)


def rule_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Per decoder x window: the number of subjects the window dominates for, the verdict (all of them) and the
    limiting subject (smallest margin)."""
    out = []
    for (decoder, window), g in cells.groupby(list(GROUP_KEYS), sort=True):
        worst = g.loc[g["margin_ms"].idxmin()]
        out.append({"decoder": decoder, "window_s": window, "n_subjects": g["subject"].nunique(),
                    "n_subjects_dominated": int(g["window_dominates"].sum()),
                    "window_dominates": bool(g["window_dominates"].all()), "margin_min_ms": float(worst["margin_ms"]),
                    "limiting_subject": int(worst["subject"]), "limiting_night": int(worst[NIGHT]),
                    "limiting_measured_p99_ms": float(worst["measured_p99_ms"])})
    return pd.DataFrame(out)


def budget_tables(rows: pd.DataFrame, budget: Mapping[str, Any], delay: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cells = cell_budget(rows, budget["stages"], budget["total_stage"], budget["filter_delay_allowance_ms"])
    return {"cells_output": cells,
            "output": budget_table(cells, budget["stages"], budget["total_stage"], filter_delay_band(delay),
                                   budget["step_wait_ms"]),
            "rule_output": rule_table(cells)}


# --- consistency ----------------------------------------------------------------------------------------------------

def latency_benchmark_rows(consistency: Mapping[str, Any], seed: int) -> pd.DataFrame:
    """The latency-benchmark rows of every launch on the consumer's thread setting and path."""
    rows = pd.concat([pd.read_csv(resolve_path(consistency["latency_rows"].format(seed=seed, launch=launch)))
                      for launch in consistency["launches"]], ignore_index=True)
    rows = rows[(rows["thread_setting"] == consistency["thread_setting"]) & (rows["path"] == consistency["path"])]
    if rows.empty:
        raise ValueError(f"no latency-benchmark rows for thread setting {consistency['thread_setting']!r} and path "
                         f"{consistency['path']!r}")
    return rows


def consistency_table(rows: pd.DataFrame, bench: pd.DataFrame, inference: str) -> pd.DataFrame:
    """Per cell x launch: replay inference p50 / p99 against the benchmark's as ratios and gaps, and both processor
    performance readings with their ratio. Every cell needs a benchmark row in every launch, with the same model
    hash."""
    keys = list(MODEL_KEYS)
    mine = rows[[*keys, NIGHT, "model_sha256", f"{inference}_p50_ms", f"{inference}_p99_ms",
                 f"consumer_{PERF}", "consumer_cpu_perf_total_pct"]]
    mine = mine.rename(columns={f"{inference}_p50_ms": "replay_p50_ms", f"{inference}_p99_ms": "replay_p99_ms",
                                f"consumer_{PERF}": f"replay_{PERF}",
                                "consumer_cpu_perf_total_pct": "replay_cpu_perf_total_pct"})
    theirs = bench[[*keys, "launch", "model_sha256", "p50_ms", "p99_ms", PERF, "cpu_perf_total_pct"]]
    theirs = theirs.rename(columns={"model_sha256": "bench_model_sha256", "p50_ms": "bench_p50_ms",
                                    "p99_ms": "bench_p99_ms", PERF: f"bench_{PERF}",
                                    "cpu_perf_total_pct": "bench_cpu_perf_total_pct"})
    merged = mine.merge(theirs, on=keys, how="left", validate="one_to_many")
    if merged["launch"].isna().any():
        lost = merged.loc[merged["launch"].isna(), keys].drop_duplicates()
        raise ValueError(f"cells without a latency-benchmark row: {lost.to_dict('records')}")
    launches = merged.groupby(keys)["launch"].nunique()
    if launches.nunique() > 1 or len(merged) != len(mine) * int(launches.iloc[0]):
        raise ValueError("the cells do not have the same latency-benchmark launches")
    if (merged["model_sha256"] != merged["bench_model_sha256"]).any():
        raise ValueError("the replay and the latency benchmark timed different model files (SHA-256 differs)")
    merged = merged.drop(columns="bench_model_sha256")
    merged["launch"] = merged["launch"].astype(int)
    for q in (50, 99):
        merged[f"ratio_p{q}"] = merged[f"replay_p{q}_ms"] / merged[f"bench_p{q}_ms"]
        merged[f"gap_p{q}_ms"] = merged[f"replay_p{q}_ms"] - merged[f"bench_p{q}_ms"]
    merged["perf_ratio"] = merged[f"replay_{PERF}"] / merged[f"bench_{PERF}"]
    # The p50 ratio that would remain if the replay's core had run at the benchmark's frequency (time ~ 1 / frequency).
    merged["ratio_p50_at_bench_perf"] = merged["ratio_p50"] * merged["perf_ratio"]
    return merged.sort_values([*keys, "launch"]).reset_index(drop=True)


SUMMARISED = ("ratio_p50", "ratio_p99", "gap_p50_ms", "gap_p99_ms", "perf_ratio", "ratio_p50_at_bench_perf")


def consistency_summary(table: pd.DataFrame) -> pd.DataFrame:
    grouped = table.groupby([*GROUP_KEYS, "launch"], sort=True)
    summary = grouped.agg(n_subjects=("subject", "nunique"), nights=(NIGHT, lambda n: ",".join(map(str, sorted(set(n))))))
    for column in SUMMARISED:
        agg = grouped[column].agg(["median", "min", "max"])
        summary[[f"{column}_median", f"{column}_min", f"{column}_max"]] = agg.to_numpy()
    return summary.reset_index()


# --- script -------------------------------------------------------------------------------------------------------

def outputs(config: Mapping[str, Any], seed: int) -> dict[str, dict[str, Any]]:
    keys = {"budget": ("cells_output", "output", "rule_output"), "consistency": ("output", "summary_output")}
    return {section: {key: resolve_path(config[section][key].format(seed=seed)) for key in names}
            for section, names in keys.items()}


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    check_seed(config, seed)
    paths = outputs(config, seed)
    refuse_existing(path for section in paths.values() for path in section.values())
    rows = night_rows(config, seed)
    budget = config["budget"]
    tables = budget_tables(rows, budget, pd.read_csv(resolve_path(budget["filter_delay"])))
    for key, table in tables.items():
        write_table(table, paths["budget"][key], provenance)
    consistency = config["consistency"]
    if (inference := "inference") not in budget["stages"]:
        raise ValueError("the budget stages must include the inference stage")
    table = consistency_table(rows, latency_benchmark_rows(consistency, seed), inference)
    write_table(table, paths["consistency"]["output"], provenance)
    summary = consistency_summary(table)
    write_table(summary, paths["consistency"]["summary_output"], provenance)
    print(tables["rule_output"].to_string(index=False))
    shown = ["decoder", "window_s", "launch", "ratio_p50_median", "ratio_p50_min", "ratio_p50_max",
             "gap_p50_ms_median", "perf_ratio_median", "ratio_p50_at_bench_perf_median"]
    print(summary[shown].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
