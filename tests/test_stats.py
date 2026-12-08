"""Tests for the statistics module and the run_stats script."""

import copy

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats as sps

from mi_latency import stats
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.scripts import run_stats

CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
N = 9


def table(columns: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(columns, index=pd.Index(range(1, N + 1), name=stats.SUBJECT))


# --- per-subject values ------------------------------------------------------------------------------------------

def test_subject_means_average_seeds_only():
    scores = pd.DataFrame({stats.SUBJECT: [1, 1, 1, 2], stats.DECODER: ["a", "a", "b", "a"],
                           stats.WINDOW: [0.5] * 4, "seed": [0, 1, 0, 0], "kappa": [0.2, 0.4, 0.5, 0.1]})
    out = stats.subject_means(scores, "kappa").set_index([stats.SUBJECT, stats.DECODER]).kappa
    assert out[(1, "a")] == pytest.approx(0.3) and out[(1, "b")] == 0.5 and out[(2, "a")] == 0.1


def test_wide_refuses_incomplete_blocks():
    values = pd.DataFrame({stats.SUBJECT: [1, 1, 2], stats.DECODER: ["a", "b", "a"], "kappa": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError, match="incomplete"):
        stats.wide(values, "kappa", stats.DECODER)


# --- tests -------------------------------------------------------------------------------------------------------

def test_friedman_matches_scipy_and_needs_three_conditions():
    rng = np.random.default_rng(0)
    data = table({c: rng.normal(size=N) for c in "abcd"})
    expected = sps.friedmanchisquare(*(data[c] for c in data))
    assert stats.friedman(data)["p"] == pytest.approx(expected.pvalue)
    with pytest.raises(ValueError, match="at least 3"):
        stats.friedman(data[["a", "b"]])


def test_wilcoxon_method_choice():
    assert stats.wilcoxon_method(np.array([0.1, -0.2, 0.3])) == "exact"
    assert stats.wilcoxon_method(np.array([0.1, 0.0, 0.3])) == "permutation"   # zero
    assert stats.wilcoxon_method(np.array([0.1, -0.1, 0.3])) == "permutation"  # tied magnitudes
    assert stats.wilcoxon_method(np.r_[0.0, np.arange(1, 14)]) == "asymptotic"  # 14 differences: beyond scipy's limit


def test_pairwise_wilcoxon_with_ties_uses_scipys_permutation_null():
    base = np.arange(1, N + 1) / 100
    a = base + np.r_[0.0, np.full(N - 1, 0.01)]  # one zero difference, eight tied ones
    data = table({"a": a, "b": base, "c": base - 1})
    row = stats.pairwise_wilcoxon(data, alpha=0.05).set_index(["decoder_a", "decoder_b"]).loc[("a", "b")]
    expected = sps.wilcoxon(a, base, zero_method="wilcox", method=sps.PermutationMethod()).pvalue
    assert row["method"] == "permutation" and row["p"] == pytest.approx(expected)
    assert row["p"] == pytest.approx(2 / 2 ** (N - 1))  # all 8 non-zero differences positive
    assert row["p"] < sps.wilcoxon(a, base, zero_method="wilcox", method="asymptotic").pvalue


def test_pairwise_wilcoxon_smallest_exact_p_and_holm():
    base = np.arange(1, N + 1) / 100
    data = table({"a": base + np.arange(1, N + 1) / 1000, "b": base, "c": base - 1})
    pairs = stats.pairwise_wilcoxon(data, alpha=0.05).set_index(["decoder_a", "decoder_b"])
    assert pairs.loc[("a", "b"), "p"] == pytest.approx(2 / 2 ** N)  # all 9 differences positive, distinct
    assert pairs.loc[("a", "b"), "method"] == "exact" and pairs.loc[("a", "b"), "mean_diff"] > 0
    raw = pairs["p"].to_numpy()
    order = np.argsort(raw)
    adjusted = np.maximum.accumulate(np.minimum(1, raw[order] * (len(raw) - np.arange(len(raw)))))
    np.testing.assert_allclose(pairs["p_holm"].to_numpy()[order], adjusted)
    assert pairs["reject"].tolist() == (pairs["p_holm"] <= 0.05).tolist()


def test_pairwise_wilcoxon_identical_columns_give_p_one():
    data = table({"a": np.ones(N), "b": np.ones(N), "c": np.arange(N, dtype=float)})
    pairs = stats.pairwise_wilcoxon(data, alpha=0.05).set_index(["decoder_a", "decoder_b"])
    assert pairs.loc[("a", "b"), "p"] == 1.0 and pairs.loc[("a", "b"), "n_nonzero"] == 0


def page(data, seed=0, n_resamples=2000):
    return stats.page_trend(data, n_resamples, np.random.default_rng(seed))


def test_page_trend_detects_increase_in_column_order():
    rng = np.random.default_rng(1)
    rising = table({w: np.arange(N) * 0 + i + rng.normal(scale=0.1, size=N) for i, w in enumerate([0.5, 1, 2])})
    result = page(rising)
    assert result["p"] < 0.01 and result["method"] == "exact" and result["n_subjects_tied"] == 0
    assert page(rising[[2, 1, 0.5]])["p"] > 0.9
    with pytest.raises(ValueError, match="at least 3"):
        page(rising[[0.5, 1]])


def test_page_trend_without_ties_matches_scipy_exact():
    rng = np.random.default_rng(2)
    data = table({w: rng.normal(size=N) for w in [0.5, 1, 1.5, 2, 3]})
    assert page(data)["p"] == pytest.approx(sps.page_trend_test(data.to_numpy(), method="exact").pvalue)


def test_page_trend_with_ties_uses_a_reproducible_permutation_null():
    rng = np.random.default_rng(3)
    data = table({w: rng.normal(size=N) + 0.3 * i for i, w in enumerate([0.5, 1, 1.5, 2, 3])})
    data.iloc[0, 1] = data.iloc[0, 2]  # one subject with two tied windows
    first, second = page(data, n_resamples=20000), page(data, n_resamples=20000)
    assert first == second
    assert first["method"] == "permutation" and first["n_subjects_tied"] == 1
    assert first["L"] == pytest.approx(sps.page_trend_test(data.to_numpy()).statistic)
    assert first["p"] == pytest.approx(sps.page_trend_test(data.to_numpy(), method="exact").pvalue, abs=0.01)
    constant = table({w: np.ones(N) for w in [0.5, 1, 2]})  # every value tied: no trend, p = 1
    assert page(constant)["p"] == 1.0 and page(constant)["n_subjects_tied"] == N


def test_holm_family():
    reject, adjusted = stats.holm([0.01, 0.04, 0.03], alpha=0.05)
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])
    assert reject.tolist() == [True, False, False]


# --- bootstrap and verdicts --------------------------------------------------------------------------------------

def test_paired_bootstrap_is_reproducible_and_brackets_the_mean():
    diff = np.linspace(-0.1, 0.2, N)
    first = stats.paired_bootstrap(diff, 2000, 0.95, np.random.default_rng(3))
    second = stats.paired_bootstrap(diff, 2000, 0.95, np.random.default_rng(3))
    assert first == second
    mean, lower, upper = first
    assert lower < mean < upper and mean == pytest.approx(diff.mean())


def test_paired_bootstrap_constant_and_empty():
    assert stats.paired_bootstrap(np.full(N, 0.02), 100, 0.95, np.random.default_rng(0)) == pytest.approx(
        (0.02, 0.02, 0.02))
    with pytest.raises(ValueError):
        stats.paired_bootstrap(np.array([]), 100, 0.95, np.random.default_rng(0))


@pytest.mark.parametrize(("mean", "lower", "upper", "within", "equivalent"), [
    (-0.03, -0.06, 0.00, True, False),
    (-0.03, -0.04, -0.01, True, True),
    (-0.06, -0.09, -0.02, False, False),
    (0.05, 0.03, 0.05, True, True),   # the margin itself counts as inside
])
def test_margin_verdict(mean, lower, upper, within, equivalent):
    assert stats.margin_verdict(mean, lower, upper, 0.05) == {"within_margin": within, "equivalent": equivalent}


def test_best_windows_counts_subjects_and_breaks_ties_short():
    values = pd.DataFrame({stats.SUBJECT: [1, 1, 2, 2], stats.DECODER: "a", stats.WINDOW: [0.5, 2.0] * 2,
                           "itr": [30.0, 10.0, 5.0, 5.0]})
    row = stats.best_windows(values, "itr").iloc[0]
    assert row.best_window_s == 0.5 and row.best_mean == pytest.approx(17.5)
    assert (row["n_subjects_best_0.5s"], row["n_subjects_best_2s"]) == (2, 0)  # subject 2 tied -> shorter window


# --- script ------------------------------------------------------------------------------------------------------

def fake_scores(rng, decoders, windows, seeds):
    rows = []
    for subject in range(1, N + 1):
        for decoder in decoders:
            for w in windows:
                for seed in seeds:
                    accuracy = 0.4 + 0.05 * w + rng.normal(scale=0.03)
                    rows.append({stats.SUBJECT: subject, stats.DECODER: decoder, stats.WINDOW: w, "seed": seed,
                                 "accuracy": accuracy, "kappa": (4 * accuracy - 1) / 3,
                                 "itr_bits_per_min": 10 / w + rng.normal()})
    return pd.DataFrame(rows)


def test_run_stats_writes_every_table(tmp_path):
    rng = np.random.default_rng(0)
    windows = CONFIG["windows"]["lengths_s"]
    fake_scores(rng, ["csp_lda", "tangent_space"], windows, [0]).to_csv(tmp_path / "classical.csv", index=False)
    for seed in (0, 1):
        fake_scores(rng, ["eegnet", "shallow"], windows, [seed]).to_csv(tmp_path / f"deep_{seed}.csv", index=False)
    config = copy.deepcopy(CONFIG)
    config["offline"] |= {"seeds": [0, 1], "output": str(tmp_path / "deep_{seed}.csv")}
    config["statistics"] |= {"classical_results": str(tmp_path / "classical.csv"),
                             "output_dir": str(tmp_path / "stats"), "bootstrap_resamples": 500}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run_stats.main(["--config", str(path), "--seed", "0"])
    out = {name: pd.read_csv(tmp_path / "stats" / f"{name}.csv") for name in ("friedman", "wilcoxon", "page", "h2", "h4")}
    assert len(out["friedman"]) == len(windows) and len(out["wilcoxon"]) == 6 * len(windows)
    assert len(out["page"]) == 4 and (out["page"].p < 0.01).all()  # the fake accuracy rises with the window
    assert out["h2"][stats.WINDOW].tolist() == [w for w in windows if w <= 1.0]
    assert (out["h4"].best_window_s == min(windows)).all()  # the fake ITR falls with the window
    assert all("git_commit" in t.columns for t in out.values())


def test_run_stats_refuses_a_decoder_in_both_inputs(tmp_path):
    rng = np.random.default_rng(0)
    fake_scores(rng, ["eegnet"], [0.5], [0]).to_csv(tmp_path / "classical.csv", index=False)
    fake_scores(rng, ["eegnet"], [0.5], [0]).to_csv(tmp_path / "deep_0.csv", index=False)
    config = copy.deepcopy(CONFIG)
    config["offline"] |= {"seeds": [0], "output": str(tmp_path / "deep_{seed}.csv")}
    config["statistics"]["classical_results"] = str(tmp_path / "classical.csv")
    with pytest.raises(ValueError, match="both the classical and the deep"):
        run_stats.load_scores(config)


def test_h2_is_eegnet_minus_tangent_space():
    rng = np.random.default_rng(0)
    windows = [0.5, 1.0, 2.0]
    scores = fake_scores(rng, ["csp_lda", "tangent_space", "eegnet", "shallow"], windows, [0])
    ts = scores[scores[stats.DECODER] == "tangent_space"].set_index([stats.SUBJECT, stats.WINDOW]).accuracy
    eegnet = scores[stats.DECODER] == "eegnet"
    keys = pd.MultiIndex.from_frame(scores.loc[eegnet, [stats.SUBJECT, stats.WINDOW]])
    scores.loc[eegnet, "accuracy"] = ts.reindex(keys).to_numpy() - 0.1
    settings = CONFIG["statistics"] | {"bootstrap_resamples": 200, "permutation_resamples": 200}
    h2 = run_stats.analyse(scores, settings, np.random.default_rng(0))["h2"]
    assert h2["difference"].tolist() == ["eegnet - tangent_space"] * 2
    np.testing.assert_allclose(h2["mean_diff"], -0.1)
    assert not h2["within_margin"].any()
