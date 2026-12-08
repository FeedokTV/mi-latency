"""Degenerate-checkpoint report over all seeds of the offline run: deep runs that kept an early checkpoint and runs
whose test predictions collapsed onto one class (descriptive thresholds).

    uv run python -m mi_latency.scripts.checkpoint_report --config configs/deep_2a.yaml --seed 0
"""

from collections.abc import Sequence

import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.scripts.run_offline import seeded_outputs

RUN_KEYS = ["subject", "decoder", "window_s", "seed"]
GROUP_KEYS = ["decoder", "window_s"]


def early_column(epochs: int) -> str:
    return f"kept_epoch_le_{epochs}"


def run_table(scores: pd.DataFrame, predictions: pd.DataFrame, early_epochs: Sequence[int],
              collapse_share: float) -> pd.DataFrame:
    """One row per run: kept epoch, scores, most frequent predicted class and its share, early / collapsed flags."""
    top = (predictions.groupby(RUN_KEYS).y_pred.value_counts(normalize=True)
           .rename("top_class_share").reset_index()
           .sort_values("top_class_share", ascending=False).drop_duplicates(RUN_KEYS)
           .rename(columns={"y_pred": "top_class"}))
    runs = scores[RUN_KEYS + ["best_epoch", "n_epochs", "accuracy", "kappa"]].merge(top, on=RUN_KEYS, how="left",
                                                                                     validate="one_to_one")
    if runs.top_class_share.isna().any():
        raise ValueError("score rows without per-trial predictions")
    for epochs in early_epochs:
        runs[early_column(epochs)] = runs.best_epoch <= epochs
    runs["collapsed"] = runs.top_class_share >= collapse_share
    return runs.sort_values(RUN_KEYS).reset_index(drop=True)


def _subjects(flags: pd.Series, subjects: pd.Series) -> str:
    return ";".join(str(s) for s in sorted(set(subjects[flags])))


def summary_table(runs: pd.DataFrame, early_epochs: Sequence[int]) -> pd.DataFrame:
    """One row per decoder x window: kept-epoch distribution, early and collapsed runs, and mean accuracy of the
    runs kept at or before the largest early threshold vs the others."""
    latest = early_column(max(early_epochs))
    rows = []
    for (decoder, window), group in runs.groupby(GROUP_KEYS):
        row = {"decoder": decoder, "window_s": window, "n_runs": len(group),
               "kept_epoch_min": group.best_epoch.min(), "kept_epoch_median": group.best_epoch.median(),
               "kept_epoch_max": group.best_epoch.max()}
        for epochs in early_epochs:
            row[f"n_{early_column(epochs)}"] = int(group[early_column(epochs)].sum())
        row["n_collapsed"] = int(group.collapsed.sum())
        row[f"subjects_{latest}"] = _subjects(group[latest], group.subject)
        row["subjects_collapsed"] = _subjects(group.collapsed, group.subject)
        row[f"mean_accuracy_{latest}"] = group.accuracy[group[latest]].mean()
        row["mean_accuracy_other"] = group.accuracy[~group[latest]].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    config, seed, provenance = load_run(__doc__, argv)
    settings = config["checkpoint_report"]
    scores, predictions = [], []
    for run_seed in config["offline"]["seeds"]:
        score_path, prediction_path = seeded_outputs(config["offline"], run_seed)
        scores.append(pd.read_csv(resolve_path(score_path)))
        predictions.append(pd.read_csv(resolve_path(prediction_path)))
    runs = run_table(pd.concat(scores, ignore_index=True), pd.concat(predictions, ignore_index=True),
                     settings["early_epochs"], settings["collapse_share"])
    summary = summary_table(runs, settings["early_epochs"])
    # The runs keep their own training seed; the command-line seed becomes `report_seed`.
    provenance = {("report_seed" if key == "seed" else key): value for key, value in provenance.items()}

    for table, path in ((runs, settings["runs_output"]), (summary, settings["summary_output"])):
        out = resolve_path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.assign(**provenance).to_csv(out, index=False)
        print(f"wrote {out}")
    print(summary.drop(columns=[c for c in summary.columns if c.startswith("subjects_")]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
