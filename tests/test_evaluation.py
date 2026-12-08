"""evaluation.py: metric values from their definitions, and edge cases."""

import math

import numpy as np
import pytest

from mi_latency import evaluation
from mi_latency.evaluation import (ARTIFACT_FREE_PREFIX, accuracy, chance_threshold, cohen_kappa, evaluate_subject,
                                   itr_bits_per_min, leave_one_run_out, score, wolpaw_bits)

FOUR = ["left_hand", "right_hand", "feet", "tongue"]


def kappa_from_confusion(y_true, y_pred, labels) -> float:
    """Schlögl et al. 2007, eqs. 19.1-19.3, written out independently of the implementation."""
    index = {label: i for i, label in enumerate(labels)}
    confusion = np.zeros((len(labels), len(labels)))
    for t, p in zip(y_true, y_pred):
        confusion[index[t], index[p]] += 1
    n = confusion.sum()
    p0 = np.trace(confusion) / n
    pe = np.sum(confusion.sum(axis=0) * confusion.sum(axis=1)) / n**2
    return (p0 - pe) / (1 - pe)


# --- accuracy ----------------------------------------------------------------


def test_accuracy():
    assert accuracy(["a", "b", "a", "b"], ["a", "b", "b", "b"]) == 0.75


@pytest.mark.parametrize(("y_true", "y_pred"), [([], []), (["a"], ["a", "b"]), ([["a"]], [["a"]])])
def test_label_checks(y_true, y_pred):
    with pytest.raises(ValueError):
        accuracy(y_true, y_pred)


# --- cohen_kappa -------------------------------------------------------------


def balanced_predictions(p_correct: float, n_per_class: int = 72, seed: int = 0):
    """Balanced true labels (as in all 288 test trials); a share `p_correct` predicted right, the rest shifted."""
    rng = np.random.default_rng(seed)
    y_true = np.repeat(FOUR, n_per_class)
    wrong = rng.random(y_true.size) >= p_correct
    shifted = np.array([FOUR[(FOUR.index(c) + 1) % 4] for c in y_true])
    return y_true, np.where(wrong, shifted, y_true)


@pytest.mark.parametrize("p_correct", [0.0, 0.3, 0.6, 0.9])
def test_kappa_balanced_equals_chance_corrected_accuracy(p_correct):
    """Schlögl et al. 2007, eq. 19.6: with balanced true classes kappa = (M p0 - 1) / (M - 1)."""
    y_true, y_pred = balanced_predictions(p_correct)
    p0 = accuracy(y_true, y_pred)
    assert cohen_kappa(y_true, y_pred, FOUR) == pytest.approx((4 * p0 - 1) / 3)


def test_kappa_unbalanced_uses_marginals():
    y_true = ["a"] * 6 + ["b"] * 2
    y_pred = ["a"] * 5 + ["b"] + ["b", "a"]
    kappa = cohen_kappa(y_true, y_pred, ["a", "b"])
    assert kappa == pytest.approx(kappa_from_confusion(y_true, y_pred, ["a", "b"]))
    assert kappa != pytest.approx((2 * accuracy(y_true, y_pred) - 1) / 1)


def test_kappa_random_cases_match_written_out_formula():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y_true, y_pred = rng.choice(FOUR, 50), rng.choice(FOUR, 50)
        assert cohen_kappa(y_true, y_pred, FOUR) == pytest.approx(kappa_from_confusion(y_true, y_pred, FOUR))


def test_kappa_perfect_constant_and_below_chance():
    y_true = np.repeat(FOUR, 3)
    assert cohen_kappa(y_true, y_true, FOUR) == pytest.approx(1.0)
    assert cohen_kappa(y_true, ["feet"] * 12, FOUR) == pytest.approx(0.0)
    assert cohen_kappa(*balanced_predictions(0.0), FOUR) < 0


def test_kappa_two_classes():
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"]) == pytest.approx(0.5)


def test_kappa_class_absent_from_subset_is_allowed():
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "b"], ["a", "b", "c", "d"]) == pytest.approx(
        kappa_from_confusion(["a", "b", "a"], ["a", "b", "b"], ["a", "b", "c", "d"]))


def test_kappa_undefined_for_a_single_class():
    assert math.isnan(cohen_kappa(["a", "a"], ["a", "a"], ["a", "b"]))


def test_kappa_rejects_unknown_label():
    with pytest.raises(ValueError, match="not in the class set"):
        cohen_kappa(["a", "x"], ["a", "a"], ["a", "b"])


# --- Wolpaw ITR --------------------------------------------------------------


def bits_by_hand(p: float, m: int) -> float:
    return math.log2(m) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / (m - 1))


@pytest.mark.parametrize(("p", "m"), [(0.9, 2), (0.6, 2), (0.5, 4), (0.75, 4), (0.99, 4)])
def test_wolpaw_bits_known_values(p, m):
    assert wolpaw_bits(p, m) == pytest.approx(bits_by_hand(p, m))


def test_wolpaw_bits_at_perfect_accuracy_is_log2_m():
    assert wolpaw_bits(1.0, 2) == 1.0
    assert wolpaw_bits(1.0, 4) == 2.0


@pytest.mark.parametrize(("p", "m"), [(0.25, 4), (0.1, 4), (0.0, 4), (0.5, 2), (0.3, 2)])
def test_wolpaw_bits_zero_at_or_below_chance(p, m):
    assert wolpaw_bits(p, m) == 0.0


def test_wolpaw_bits_increase_with_accuracy():
    bits = [wolpaw_bits(p, 4) for p in np.linspace(0.26, 1.0, 30)]
    assert np.all(np.diff(bits) > 0)


@pytest.mark.parametrize(("p", "m"), [(-0.1, 4), (1.1, 4), (0.5, 1), (0.5, 0)])
def test_wolpaw_bits_rejects_invalid(p, m):
    with pytest.raises(ValueError):
        wolpaw_bits(p, m)


def test_itr_per_minute():
    assert itr_bits_per_min(1.0, 4, 2.0) == pytest.approx(60.0)
    assert itr_bits_per_min(0.75, 4, 0.5) == pytest.approx(bits_by_hand(0.75, 4) * 120)


@pytest.mark.parametrize("selection_s", [0.0, -1.0])
def test_itr_rejects_non_positive_time(selection_s):
    with pytest.raises(ValueError, match="selection time"):
        itr_bits_per_min(0.9, 4, selection_s)


# --- chance threshold --------------------------------------------------------

# Combrisson & Jerbi 2015, Table 1 (rounded to the first digit in the paper).
TABLE_1 = [
    (20, 2, 0.05, 0.700), (20, 2, 0.01, 0.750), (40, 2, 0.05, 0.625), (100, 2, 0.05, 0.580),
    (20, 4, 0.05, 0.400), (40, 4, 0.05, 0.375), (40, 4, 0.01, 0.425), (100, 4, 0.05, 0.320),
    (200, 4, 0.05, 0.300), (500, 4, 0.05, 0.282), (500, 4, 0.01, 0.296),
]


@pytest.mark.parametrize(("n", "m", "alpha", "expected"), TABLE_1)
def test_chance_threshold_matches_combrisson_table_1(n, m, alpha, expected):
    assert chance_threshold(n, m, alpha) == pytest.approx(expected, abs=0.0005)


def test_chance_threshold_tail_probability():
    """Reaching the threshold by guessing has probability > alpha, exceeding it has probability <= alpha."""
    from scipy.stats import binom

    n, m, alpha = 288, 4, 0.05
    k = round(chance_threshold(n, m, alpha) * n)
    assert binom.sf(k, n, 1 / m) <= alpha < binom.sf(k - 1, n, 1 / m)


def test_chance_threshold_falls_towards_one_over_m():
    thresholds = [chance_threshold(n, 4, 0.05) for n in (20, 100, 1000, 100000)]
    assert np.all(np.diff(thresholds) < 0)
    assert thresholds[-1] == pytest.approx(0.25, abs=0.005)


@pytest.mark.parametrize(("n", "m", "alpha"), [(0, 4, 0.05), (10, 1, 0.05), (10, 4, 0.0), (10, 4, 1.0)])
def test_chance_threshold_rejects_invalid(n, m, alpha):
    with pytest.raises(ValueError):
        chance_threshold(n, m, alpha)


# --- score -------------------------------------------------------------------


def test_score_all_metrics():
    y_true, y_pred = balanced_predictions(0.6)
    row = score(y_true, y_pred, FOUR, window_s=2.0, alpha=0.05)
    p = accuracy(y_true, y_pred)
    assert set(row) == {"n_trials", "accuracy", "kappa", "itr_bits_per_min", "chance_threshold", "above_chance"}
    assert row["n_trials"] == 288
    assert row["accuracy"] == p
    assert row["kappa"] == pytest.approx((4 * p - 1) / 3)
    assert row["itr_bits_per_min"] == pytest.approx(bits_by_hand(p, 4) * 30)  # T = W = 2 s
    assert row["chance_threshold"] == chance_threshold(288, 4, 0.05)
    assert row["above_chance"] is True


def test_score_below_chance():
    y_true = np.repeat(FOUR, 10)
    row = score(y_true, ["feet"] * 40, FOUR, window_s=1.0, alpha=0.05)
    assert row["itr_bits_per_min"] == 0.0
    assert row["above_chance"] is False


def test_score_keeps_class_count_for_subsets():
    """Artifact-free subsets may lack a class; N stays 4 for ITR and the chance threshold."""
    row = score(["a", "b", "b"], ["a", "b", "b"], ["a", "b", "c", "d"], window_s=1.0, alpha=0.05)
    assert row["itr_bits_per_min"] == pytest.approx(120.0)
    assert row["chance_threshold"] == chance_threshold(3, 4, 0.05)


def test_score_at_exact_threshold_is_not_above_chance():
    n = 40
    k = round(chance_threshold(n, 4, 0.05) * n)
    y_true = np.repeat(FOUR, n // 4)
    y_pred = np.array(y_true, copy=True)
    y_pred[k:] = [FOUR[(FOUR.index(c) + 1) % 4] for c in y_true[k:]]
    assert evaluation.accuracy(y_true, y_pred) == k / n
    assert score(y_true, y_pred, FOUR, window_s=1.0, alpha=0.05)["above_chance"] is False


# --- evaluate_subject ----------------------------------------------------------


class FixedDecoder:
    """Returns preset predictions; records what it was given."""

    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def fit(self, X, y):
        self.fit_y = np.asarray(y)
        return self

    def predict(self, X):
        return self.predictions[:len(X)]


def make_trials(y, artifact=None):
    from mi_latency.data import Trials

    y = np.asarray(y)
    artifact = np.zeros(len(y), bool) if artifact is None else np.asarray(artifact)
    return Trials(X=np.zeros((len(y), 2, 5)), y=y, artifact=artifact, run=np.repeat([0, 1], len(y) // 2))


def test_evaluate_subject_scores_all_and_artifact_free_trials():
    train = make_trials(np.repeat(FOUR, 2))
    test_y = np.repeat(FOUR, 2)
    predicted = test_y.copy()
    predicted[:2] = "tongue"  # both left_hand trials wrong
    artifact = np.array([True, False, False, False, False, False, False, True])
    row, trials = evaluate_subject(FixedDecoder(predicted), train, make_trials(test_y, artifact), FOUR, window_s=1.0,
                                   alpha=0.05)
    assert row["n_trials"] == 8 and row["accuracy"] == 0.75
    assert row[ARTIFACT_FREE_PREFIX + "n_trials"] == 6
    assert row[ARTIFACT_FREE_PREFIX + "accuracy"] == pytest.approx(5 / 6)
    assert set(row) == set(score(test_y, predicted, FOUR, 1.0, 0.05)) | {
        ARTIFACT_FREE_PREFIX + key for key in score(test_y, predicted, FOUR, 1.0, 0.05)}
    assert list(trials.columns) == ["trial", "run", "y_true", "y_pred", "artifact"]
    assert list(trials["y_pred"]) == list(predicted)
    assert list(trials["artifact"]) == list(artifact)


def test_evaluate_subject_fits_on_training_labels():
    train, test = make_trials(["a", "b", "a", "b"]), make_trials(["b", "b", "a", "a"])
    model = FixedDecoder(["a", "a", "a", "a"])
    evaluate_subject(model, train, test, ["a", "b"], window_s=1.0, alpha=0.05)
    assert list(model.fit_y) == ["a", "b", "a", "b"]


def test_evaluate_subject_without_artifact_free_trials_raises():
    test = make_trials(["a", "b"], artifact=[True, True])
    with pytest.raises(ValueError, match="no trials"):
        evaluate_subject(FixedDecoder(["a", "b"]), make_trials(["a", "b"]), test, ["a", "b"], 1.0, 0.05)


# --- leave_one_run_out -----------------------------------------------------------


class RecordingDecoder:
    """Predicts the most common training label; records the runs it was trained and tested on."""

    def __init__(self, log):
        self.log = log

    def fit(self, X, y):
        values, counts = np.unique(y, return_counts=True)
        self.majority = values[np.argmax(counts)]
        self.log.append({"fit_runs": set(X[:, 0, 0].astype(int))})
        return self

    def predict(self, X):
        self.log[-1]["test_runs"] = set(X[:, 0, 0].astype(int))
        return np.full(len(X), self.majority)


def run_trials(y, runs):
    """Trials whose first sample holds the run index, so the decoder can see where its data came from."""
    from mi_latency.data import Trials

    runs = np.asarray(runs)
    X = np.zeros((len(runs), 2, 5))
    X[:, 0, 0] = runs
    return Trials(X=X, y=np.asarray(y), artifact=np.zeros(len(runs), bool), run=runs)


def test_leave_one_run_out_holds_out_each_run_once():
    log = []
    trials = run_trials(["a", "b", "a", "b", "a", "b"], [0, 0, 1, 1, 2, 2])
    predicted = leave_one_run_out(lambda: RecordingDecoder(log), trials)
    assert len(log) == 3  # one fresh model per run
    for entry in log:
        assert len(entry["test_runs"]) == 1
        assert entry["test_runs"].isdisjoint(entry["fit_runs"])
        assert entry["fit_runs"] | entry["test_runs"] == {0, 1, 2}
    assert predicted.shape == (6,)


def test_leave_one_run_out_predictions_land_on_their_trials():
    # the majority label of the other runs differs per held-out run
    trials = run_trials(["a", "a", "b", "b", "b", "a"], [0, 0, 1, 1, 2, 2])
    predicted = leave_one_run_out(lambda: RecordingDecoder([]), trials)
    assert list(predicted) == ["b", "b", "a", "a", "a", "a"]


def test_leave_one_run_out_needs_two_runs():
    with pytest.raises(ValueError, match="at least 2 runs"):
        leave_one_run_out(lambda: RecordingDecoder([]), run_trials(["a", "b"], [0, 0]))


def test_trials_select():
    trials = run_trials(["a", "b", "c"], [0, 1, 2])
    chosen = trials.select([True, False, True])
    assert list(chosen.y) == ["a", "c"] and list(chosen.run) == [0, 2] and chosen.X.shape == (2, 2, 5)
    with pytest.raises(ValueError, match="mask"):
        trials.select([True, False])
