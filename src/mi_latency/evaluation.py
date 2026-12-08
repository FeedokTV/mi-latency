"""Classification metrics: accuracy, Cohen's kappa, Wolpaw ITR, binomial chance level.

- Kappa takes the chance agreement from the class marginals, pe = sum(n:i * ni:) / N^2 (Schlögl et al. 2007,
  eqs. 19.2-19.3). With balanced true classes it equals (M * p0 - 1) / (M - 1) (their eq. 19.6).
- ITR in bits per selection, B = log2 M + p log2 p + (1 - p) log2((1 - p) / (M - 1)) (Wolpaw et al. 2000, as
  given by Schlögl et al. 2007, eq. 19.9); B = 0 when p <= 1/M.
- Chance threshold St(alpha) = binoinv(1 - alpha, n, 1/M) / n (Combrisson & Jerbi 2015, Sec. 2.2).
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import cohen_kappa_score

from mi_latency.data import Trials

SECONDS_PER_MINUTE = 60.0
ARTIFACT_FREE_PREFIX = "artifact_free_"  # columns of the score on trials without an artifact mark


def _check_labels(y_true: Sequence, y_pred: Sequence) -> tuple[np.ndarray, np.ndarray]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError(f"need two 1-d label arrays of equal length, got {y_true.shape} and {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("no trials to score")
    return y_true, y_pred


def _check_classes(n_classes: int) -> None:
    if n_classes < 2:
        raise ValueError(f"need at least 2 classes, got {n_classes}")


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    y_true, y_pred = _check_labels(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def cohen_kappa(y_true: Sequence, y_pred: Sequence, labels: Sequence) -> float:
    """Cohen's kappa over the class set `labels`; NaN when all labels are one class (kappa undefined)."""
    y_true, y_pred = _check_labels(y_true, y_pred)
    if unknown := (set(y_true) | set(y_pred)) - set(labels):
        raise ValueError(f"labels not in the class set: {sorted(unknown)}")
    if len(set(y_true) | set(y_pred)) == 1:
        return float("nan")
    return float(cohen_kappa_score(y_true, y_pred, labels=list(labels)))


def wolpaw_bits(p: float, n_classes: int) -> float:
    """Bits per selection for accuracy `p` among `n_classes` equiprobable classes; 0 at or below chance."""
    _check_classes(n_classes)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"accuracy must be in [0, 1], got {p}")
    if p <= 1.0 / n_classes:
        return 0.0
    bits = np.log2(n_classes) + p * np.log2(p)
    if p < 1.0:  # the error term is 0 * log2(0) = 0 at p = 1
        bits += (1.0 - p) * np.log2((1.0 - p) / (n_classes - 1))
    return float(bits)


def itr_bits_per_min(p: float, n_classes: int, selection_s: float) -> float:
    if selection_s <= 0:
        raise ValueError(f"selection time must be > 0, got {selection_s}")
    return wolpaw_bits(p, n_classes) * SECONDS_PER_MINUTE / selection_s


def chance_threshold(n_trials: int, n_classes: int, alpha: float) -> float:
    """Accuracy that random guessing reaches with probability <= alpha."""
    _check_classes(n_classes)
    if n_trials < 1:
        raise ValueError(f"need at least one trial, got {n_trials}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return float(binom.ppf(1.0 - alpha, n_trials, 1.0 / n_classes) / n_trials)


def score(y_true: Sequence, y_pred: Sequence, labels: Sequence, window_s: float,
          alpha: float) -> dict[str, float | int | bool]:
    """All metrics for one set of test trials, ITR with T = window_s. `labels` is the full class set, so M is
    fixed even when a subset lacks a class."""
    n_classes = len(labels)
    p = accuracy(y_true, y_pred)
    n = len(y_true)
    threshold = chance_threshold(n, n_classes, alpha)
    return {
        "n_trials": n,
        "accuracy": p,
        "kappa": cohen_kappa(y_true, y_pred, labels),
        "itr_bits_per_min": itr_bits_per_min(p, n_classes, window_s),
        "chance_threshold": threshold,
        "above_chance": p > threshold,
    }


def fit_predict(model: Any, train: Trials, test: Trials) -> np.ndarray:
    """Fit on the training trials, predict the test windows; models with `requires_run` also get the runs."""
    fit_params = {"run": train.run} if getattr(model, "requires_run", False) else {}
    model.fit(train.X, train.y, **fit_params)
    return np.asarray(model.predict(test.X))


def evaluate_subject(model: Any, train: Trials, test: Trials, labels: Sequence, window_s: float,
                     alpha: float) -> tuple[dict[str, Any], pd.DataFrame]:
    """Score row (all test trials, plus `artifact_free_` columns) and one prediction row per test trial."""
    predicted = fit_predict(model, train, test)
    clean = ~test.artifact
    row = score(test.y, predicted, labels, window_s, alpha)
    row |= {ARTIFACT_FREE_PREFIX + key: value
            for key, value in score(test.y[clean], predicted[clean], labels, window_s, alpha).items()}
    predictions = pd.DataFrame({"trial": np.arange(len(test)), "run": test.run, "y_true": test.y,
                                "y_pred": predicted, "artifact": test.artifact})
    return row, predictions


def leave_one_run_out(make_model: Callable[[], Any], trials: Trials) -> np.ndarray:
    """Prediction for every trial from a fresh model fitted on all other runs of the same session."""
    runs = np.unique(trials.run)
    if len(runs) < 2:
        raise ValueError(f"need at least 2 runs for leave-one-run-out, got {len(runs)}")
    predicted = np.empty(len(trials), dtype=trials.y.dtype)
    for run in runs:
        held_out = trials.run == run
        predicted[held_out] = fit_predict(make_model(), trials.select(~held_out), trials.select(held_out))
    return predicted
