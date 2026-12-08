"""Degenerate-checkpoint report on small hand-made results tables."""

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import checkpoint_report
from mi_latency.scripts.checkpoint_report import run_table, summary_table

CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
EARLY = [3, 10]


def tables():
    """Subject 1 kept epoch 2 and predicts 'a' 9 of 10 times; subject 2 kept epoch 40 and predicts evenly."""
    scores = pd.DataFrame({"subject": [1, 2], "decoder": "eegnet", "window_s": 0.5, "seed": 0,
                           "best_epoch": [2, 40], "n_epochs": 500, "accuracy": [0.25, 0.6], "kappa": [0.0, 0.47]})
    predictions = pd.concat([
        pd.DataFrame({"subject": 1, "decoder": "eegnet", "window_s": 0.5, "seed": 0, "y_pred": ["a"] * 9 + ["b"]}),
        pd.DataFrame({"subject": 2, "decoder": "eegnet", "window_s": 0.5, "seed": 0, "y_pred": ["a", "b"] * 5}),
    ], ignore_index=True)
    return scores, predictions


def test_run_table_flags_early_and_collapsed_runs():
    runs = run_table(*tables(), EARLY, collapse_share=0.9)
    first, second = runs.iloc[0], runs.iloc[1]
    assert (first.top_class, first.top_class_share) == ("a", pytest.approx(0.9))
    assert first.kept_epoch_le_3 and first.kept_epoch_le_10 and first.collapsed
    assert second.top_class_share == pytest.approx(0.5)
    assert not (second.kept_epoch_le_3 or second.kept_epoch_le_10 or second.collapsed)


def test_collapse_threshold_is_inclusive_and_configurable():
    assert run_table(*tables(), EARLY, collapse_share=0.9).collapsed.tolist() == [True, False]
    assert run_table(*tables(), EARLY, collapse_share=0.95).collapsed.tolist() == [False, False]


def test_scores_without_predictions_are_refused():
    scores, predictions = tables()
    with pytest.raises(ValueError, match="without per-trial predictions"):
        run_table(scores, predictions[predictions.subject == 1], EARLY, 0.9)


def test_summary_counts_subjects_and_accuracies():
    summary = summary_table(run_table(*tables(), EARLY, 0.9), EARLY).iloc[0]
    assert summary.n_runs == 2
    assert (summary.kept_epoch_min, summary.kept_epoch_median, summary.kept_epoch_max) == (2, 21, 40)
    assert (summary.n_kept_epoch_le_3, summary.n_kept_epoch_le_10, summary.n_collapsed) == (1, 1, 1)
    assert summary.subjects_kept_epoch_le_10 == "1" and summary.subjects_collapsed == "1"
    assert summary.mean_accuracy_kept_epoch_le_10 == pytest.approx(0.25)
    assert summary.mean_accuracy_other == pytest.approx(0.6)


def test_summary_without_early_runs_has_empty_subjects_and_nan_accuracy():
    scores, predictions = tables()
    scores["best_epoch"] = [50, 60]
    summary = summary_table(run_table(scores, predictions, EARLY, 0.9), EARLY).iloc[0]
    assert summary.n_kept_epoch_le_10 == 0 and summary.subjects_kept_epoch_le_10 == ""
    assert np.isnan(summary.mean_accuracy_kept_epoch_le_10)


def test_main_reads_every_seed_and_writes_both_tables(tmp_path):
    config = copy.deepcopy(CONFIG)
    config["offline"]["seeds"] = [0, 1]
    config["offline"]["output"] = str(tmp_path / "scores_seed{seed}.csv")
    config["offline"]["predictions"] = str(tmp_path / "predictions_seed{seed}.csv")
    config["checkpoint_report"]["runs_output"] = str(tmp_path / "runs.csv")
    config["checkpoint_report"]["summary_output"] = str(tmp_path / "summary.csv")
    for seed in (0, 1):
        scores, predictions = tables()
        scores.assign(seed=seed).to_csv(tmp_path / f"scores_seed{seed}.csv", index=False)
        predictions.assign(seed=seed).to_csv(tmp_path / f"predictions_seed{seed}.csv", index=False)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    checkpoint_report.main(["--config", str(path), "--seed", "0"])
    runs = pd.read_csv(tmp_path / "runs.csv")
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert len(runs) == 4 and sorted(runs.seed.unique()) == [0, 1]
    assert summary.n_runs.tolist() == [4] and summary.n_collapsed.tolist() == [2]
    assert {"git_commit", "git_dirty", "pkg_torch", "report_seed"} <= set(summary.columns)
    assert (runs.report_seed == 0).all()  # the command-line seed never overwrites a run's training seed
