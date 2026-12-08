"""Statistical tests with the subject as the unit (deep decoders: mean over seeds).

Friedman + Holm-corrected pairwise Wilcoxon per window, Page's trend test over windows, paired bootstrap
intervals for the margin, and the best window per decoder.
"""

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

SUBJECT, DECODER, WINDOW = "subject", "decoder", "window_s"
STATISTIC_TOLERANCE = 1e-9  # L is a sum of half-integer ranks: equal values must compare equal despite rounding


def subject_means(scores: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean of `metric` over seeds per subject x decoder x window."""
    return scores.groupby([SUBJECT, DECODER, WINDOW], as_index=False)[metric].mean()


def wide(values: pd.DataFrame, metric: str, columns: str) -> pd.DataFrame:
    """Subjects x `columns` table of `metric`; raises if incomplete (the tests need complete blocks)."""
    table = values.pivot(index=SUBJECT, columns=columns, values=metric)
    if table.isna().any().any():
        raise ValueError(f"incomplete subject x {columns} table for {metric}")
    return table


def friedman(table: pd.DataFrame) -> dict[str, float]:
    if table.shape[1] < 3:
        raise ValueError(f"the Friedman test needs at least 3 conditions, got {table.shape[1]}")
    result = stats.friedmanchisquare(*(table[c].to_numpy() for c in table.columns))
    return {"n_subjects": len(table), "statistic": float(result.statistic), "p": float(result.pvalue)}


WILCOXON_MAX_PERMUTATION_N = 13  # scipy's limit for its deterministic permutation test (2**13 < 9999 resamples)


def wilcoxon_method(diff: np.ndarray) -> str:
    """The null distribution scipy's `method="auto"` picks for these differences."""
    magnitudes = np.abs(diff)
    if np.all(magnitudes > 0) and len(np.unique(magnitudes)) == len(magnitudes):
        return "exact"
    return "permutation" if len(diff) <= WILCOXON_MAX_PERMUTATION_N else "asymptotic"


def pairwise_wilcoxon(table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    rows = []
    for a, b in combinations(table.columns, 2):
        diff = (table[a] - table[b]).to_numpy()
        method = wilcoxon_method(diff)
        nonzero = int(np.count_nonzero(diff))
        if nonzero == 0:
            statistic, p = np.nan, 1.0  # identical values: no evidence of a difference
        else:
            result = stats.wilcoxon(table[a], table[b], zero_method="wilcox", method="auto")
            statistic, p = float(result.statistic), float(result.pvalue)
        rows.append({"decoder_a": a, "decoder_b": b, "mean_diff": float(diff.mean()),
                     "median_diff": float(np.median(diff)), "n_nonzero": nonzero, "method": method,
                     "statistic": statistic, "p": p})
    pairs = pd.DataFrame(rows)
    pairs["reject"], pairs["p_holm"], _, _ = multipletests(pairs["p"], alpha=alpha, method="holm")
    return pairs


def page_trend(table: pd.DataFrame, n_resamples: int, rng: np.random.Generator) -> dict[str, float | str]:
    """Page's trend test that values increase along the columns in the given order.

    scipy's exact null assumes no ties; if a subject has ties, p comes from a Monte Carlo permutation of each
    subject's ranks: p = (1 + #{L* >= L}) / (1 + n_resamples)."""
    if table.shape[1] < 3:
        raise ValueError(f"Page's test needs at least 3 ordered conditions, got {table.shape[1]}")
    data = table.to_numpy()
    result = stats.page_trend_test(data)
    out = {"n_subjects": len(table), "L": float(result.statistic), "p": float(result.pvalue), "method": result.method}
    n_tied = int(sum(len(np.unique(row)) < len(row) for row in data))
    if n_tied:
        ranks = stats.rankdata(data, axis=1)
        order = rng.random((n_resamples, *ranks.shape)).argsort(axis=2)
        shuffled = np.take_along_axis(np.broadcast_to(ranks, order.shape), order, axis=2)
        null_L = shuffled.sum(axis=1) @ np.arange(1, ranks.shape[1] + 1)
        out |= {"p": float((1 + np.sum(null_L >= result.statistic - STATISTIC_TOLERANCE)) / (1 + n_resamples)),
                "method": "permutation"}
    return out | {"n_subjects_tied": n_tied}


def holm(p: Sequence[float], alpha: float) -> tuple[np.ndarray, np.ndarray]:
    reject, adjusted, _, _ = multipletests(np.asarray(p, dtype=float), alpha=alpha, method="holm")
    return reject, adjusted


def paired_bootstrap(diff: np.ndarray, n_resamples: int, level: float,
                     rng: np.random.Generator) -> tuple[float, float, float]:
    """(mean, lower, upper): mean paired difference and its percentile bootstrap interval over subjects."""
    diff = np.asarray(diff, dtype=float)
    if diff.size == 0:
        raise ValueError("no paired differences")
    means = rng.choice(diff, size=(n_resamples, diff.size), replace=True).mean(axis=1)
    tail = 100 * (1 - level) / 2
    lower, upper = np.percentile(means, [tail, 100 - tail])
    return float(diff.mean()), float(lower), float(upper)


def margin_verdict(mean: float, lower: float, upper: float, margin: float) -> dict[str, bool]:
    """'within' the margin by the point estimate; 'equivalent' only if the whole interval lies inside it."""
    return {"within_margin": abs(mean) <= margin, "equivalent": -margin <= lower and upper <= margin}


def best_windows(values: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per decoder: window with the highest mean `metric` and subject counts per best window (ties: shorter)."""
    rows = []
    for decoder, group in values.groupby(DECODER):
        table = wide(group, metric, WINDOW)
        means = table.mean()
        per_subject = table.idxmax(axis=1).value_counts()
        rows.append({DECODER: decoder, "best_window_s": float(means.idxmax()), "best_mean": float(means.max())}
                    | {f"n_subjects_best_{w:g}s": int(per_subject.get(w, 0)) for w in table.columns})
    return pd.DataFrame(rows)
