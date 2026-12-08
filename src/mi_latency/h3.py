"""H3 decision rule on the latency benchmark rows (descriptive, no significance tests).

H3a: median over subjects of p50(deep) / p50(tangent space) >= a minimum ratio at every window. H3b: (i) p99 below
the replay step and (ii) W >= factor x p99 for every cell. Each launch is judged separately, then combined.
"""

from collections.abc import Iterable, Sequence

import pandas as pd

from mi_latency.stats import DECODER, SUBJECT, WINDOW

LAUNCH, THREADS, PATH = "launch", "thread_setting", "path"
CELL = [SUBJECT, DECODER, WINDOW, THREADS, PATH]
MS_PER_S = 1000
SUPPORTED, NOT_SUPPORTED, INCONSISTENT = "supported", "not supported", "not consistent between launches"


def check_complete(rows: pd.DataFrame, keys: Sequence[str]) -> None:
    """Raise if a key combination is duplicated or if the launches do not have the same cells."""
    duplicated = rows.duplicated([LAUNCH, *keys])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} duplicated rows for {[LAUNCH, *keys]}")
    cells = {launch: set(group[list(keys)].itertuples(index=False)) for launch, group in rows.groupby(LAUNCH)}
    if len({frozenset(c) for c in cells.values()}) > 1:
        raise ValueError(f"the launches {sorted(cells)} do not have the same cells")


def h3a_ratios(rows: pd.DataFrame, deep: Iterable[str], reference: str, statistic: str) -> pd.DataFrame:
    """statistic(deep) / statistic(reference) per launch x thread setting x subject x window x deep decoder."""
    deep = list(deep)
    keys = [LAUNCH, THREADS, SUBJECT, WINDOW]
    table = rows[rows[DECODER].isin([*deep, reference])].pivot(index=keys, columns=DECODER, values=statistic)
    missing = [d for d in [*deep, reference] if d not in table]
    if missing or table.isna().any().any():
        raise ValueError(f"incomplete cells: decoders missing {missing}, empty cells {int(table.isna().sum().sum())}")
    if (table <= 0).any().any():
        raise ValueError(f"{statistic} must be positive")
    ratios = table[deep].div(table[reference], axis=0)
    return ratios.reset_index().melt(id_vars=keys, var_name=DECODER, value_name="ratio")


def h3a_summary(ratios: pd.DataFrame, min_ratio: float) -> pd.DataFrame:
    """Median and range of the ratio over subjects, and whether the median reaches `min_ratio`."""
    summary = (ratios.groupby([LAUNCH, THREADS, DECODER, WINDOW])["ratio"]
               .agg(n_subjects="size", median_ratio="median", min_ratio="min", max_ratio="max").reset_index())
    return summary.assign(holds=summary["median_ratio"] >= min_ratio)


def h3b_summary(rows: pd.DataFrame, statistic: str, step_ms: float, factor: float) -> pd.DataFrame:
    """Per cell over subjects: feasible if every tail latency < `step_ms`, dominant if every W >= factor x tail."""
    if (rows[statistic] <= 0).any():
        raise ValueError(f"{statistic} must be positive")
    cells = rows.assign(feasible=rows[statistic] < step_ms,
                        window_over_tail=rows[WINDOW] * MS_PER_S / rows[statistic])
    cells["dominant"] = cells["window_over_tail"] >= factor
    return (cells.groupby([LAUNCH, THREADS, DECODER, WINDOW])
            .agg(n_subjects=(SUBJECT, "size"), max_tail_ms=(statistic, "max"),
                 min_window_over_tail=("window_over_tail", "min"), feasible=("feasible", "all"),
                 dominant=("dominant", "all"))
            .reset_index())


def overall(holds: Iterable[bool]) -> str:
    holds = [bool(h) for h in holds]
    if not holds:
        raise ValueError("no launch")
    return SUPPORTED if all(holds) else NOT_SUPPORTED if not any(holds) else INCONSISTENT


def verdict(h3a: pd.DataFrame, h3b: pd.DataFrame) -> pd.DataFrame:
    """Per thread setting x part: whether it holds in each launch, and overall."""
    per_launch = pd.concat([
        h3a.groupby([THREADS, LAUNCH])["holds"].all().rename("H3a"),
        h3b.groupby([THREADS, LAUNCH])["feasible"].all().rename("H3b (i) feasibility"),
        h3b.groupby([THREADS, LAUNCH])["dominant"].all().rename("H3b (ii) dominance"),
    ], axis=1)
    per_launch["H3b"] = per_launch["H3b (i) feasibility"] & per_launch["H3b (ii) dominance"]
    long = per_launch.reset_index().melt(id_vars=[THREADS, LAUNCH], var_name="part", value_name="holds")
    table = long.pivot(index=[THREADS, "part"], columns=LAUNCH, values="holds")
    table.columns = [f"holds_launch{launch}" for launch in table.columns]
    table["outcome"] = [overall(row) for row in table.to_numpy()]
    return table.reset_index()


def window_summary(rows: pd.DataFrame, center: str, tail: str) -> pd.DataFrame:
    """Median of `center` and largest `tail` over subjects and launches (Fig. 2 points and whiskers)."""
    return (rows.groupby([THREADS, PATH, DECODER, WINDOW])
            .agg(**{"n_rows": (center, "size"), f"median_{center}": (center, "median"), f"max_{tail}": (tail, "max")})
            .reset_index())
