"""Tests for the within-run label-permutation null of the LORO EOG check."""

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import Trials
from mi_latency.scripts import loro_permutation_null as lpn
from test_eog_check import EVENT_ID, runs_with  # pytest puts tests/ on sys.path

CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")


@pytest.fixture(scope="module")
def short_config():
    config = copy.deepcopy(CONFIG)
    config["windows"] |= {"lengths_s": [1.0], "standard_s": 1.0}
    config["loro_permutation_null"] |= {"sources": ["eog_decoding_band"], "n_permutations": 30}
    config["decoders"] = {"tangent_space": config["decoders"]["tangent_space"]}
    return config


def test_config_sections_exist_for_both_datasets():
    for name in ("classical_2a", "classical_2b"):
        cfg = load_config(REPO_ROOT / "configs" / f"{name}.yaml")
        settings = cfg["loro_permutation_null"]
        assert set(settings["sources"]) <= set(cfg["eog_check"]["sources"])
        assert settings["n_permutations"] >= 100
        assert 0 < settings["null_quantile"] < 1
        assert settings["observed"] == cfg["eog_check"]["output"]
        assert settings["output"] != settings["observed"]


def test_permute_within_runs_keeps_counts_per_run():
    y = np.array(["a", "a", "b", "b", "c", "a", "b", "c"])
    run = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    rng = np.random.default_rng(0)
    seen_change = False
    for _ in range(20):
        out = lpn.permute_within_runs(y, run, rng)
        for r in (0, 1):
            assert sorted(out[run == r]) == sorted(y[run == r])
        seen_change |= not np.array_equal(out, y)
    assert seen_change


def test_permute_within_runs_shape_mismatch():
    with pytest.raises(ValueError, match="differ in shape"):
        lpn.permute_within_runs(np.array([1, 2]), np.array([0]), np.random.default_rng(0))


def test_null_row_counts_ties_as_at_least_and_adds_one():
    null = np.array([0.2, 0.3, 0.3, 0.5])
    row = lpn.null_row(0.3, null, 0.95)
    assert row["n_null_at_least_observed"] == 3 and row["p_value"] == pytest.approx(4 / 5)
    assert row["null_q95"] == pytest.approx(np.quantile(null, 0.95))
    assert lpn.null_row(0.9, null, 0.95)["p_value"] == pytest.approx(1 / 5)
    assert "null_q90" in lpn.null_row(0.3, null, 0.9)
    with pytest.raises(ValueError, match="quantile"):
        lpn.null_row(0.3, null, 1.0)


def test_null_accuracies_rejects_zero_permutations():
    trials = Trials(X=np.zeros((4, 1, 2)), y=np.array(["a", "b", "a", "b"]), artifact=np.zeros(4, bool),
                    run=np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="positive"):
        lpn.null_accuracies(lambda: None, trials, 0, np.random.default_rng(0))


def test_cell_rng_is_stable_and_cell_specific():
    a = lpn.cell_rng(0, 1, 0.5, "eog_low", "csp_lda").random()
    assert a == lpn.cell_rng(0, 1, 0.5, "eog_low", "csp_lda").random()
    assert a != lpn.cell_rng(0, 1, 0.5, "eog_low", "tangent_space").random()
    assert a != lpn.cell_rng(1, 1, 0.5, "eog_low", "csp_lda").random()


def test_planted_confound_has_small_p_and_noise_does_not(short_config):
    planted = lpn.subject_rows(runs_with(eog_gain=2.0), EVENT_ID, short_config, subject=1, seed=0)
    noise = lpn.subject_rows(runs_with(eog_gain=1.0), EVENT_ID, short_config, subject=1, seed=0)
    assert len(planted) == len(noise) == 1
    assert planted[0]["p_value"] == pytest.approx(1 / 31)  # no shuffle reaches the planted accuracy
    assert planted[0]["accuracy"] > planted[0]["null_q95"]
    assert noise[0]["p_value"] > 0.05
    assert noise[0]["n_permutations"] == 30 and noise[0]["n_runs"] == 3 and noise[0]["n_trials"] == 72
    assert 0.1 < noise[0]["null_mean"] < 0.4  # four classes: the null sits around chance


def test_recorded_check_must_match():
    table = pd.DataFrame({"subject": [1], "window_s": [1.0], "source": ["eog_low"], "decoder": ["csp_lda"],
                          "accuracy": [0.5]})
    lpn.check_against_recorded(table, table.assign(accuracy=[0.5]))
    with pytest.raises(ValueError, match="differ from the recorded"):
        lpn.check_against_recorded(table, table.assign(accuracy=[0.51]))
    with pytest.raises(ValueError, match="not in the recorded"):
        lpn.check_against_recorded(table, table.assign(decoder=["tangent_space"]))


def test_unknown_source_is_refused(short_config):
    config = copy.deepcopy(short_config)
    config["loro_permutation_null"]["sources"] = ["nope"]
    with pytest.raises(ValueError, match="sources not in eog_check"):
        lpn.subject_rows(runs_with(eog_gain=1.0), EVENT_ID, config, subject=1, seed=0)


def test_refuses_test_session(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("data was loaded although a test session was requested")

    monkeypatch.setattr(lpn, "load_runs", refuse)
    config = copy.deepcopy(CONFIG)
    config["eog_check"]["sessions"] = ["0train", "1test"]
    config["loro_permutation_null"]["output"] = str(tmp_path / "out.csv")
    config["dataset"]["data_dir"] = str(tmp_path / "no-data")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="test-only"):
        lpn.main(["--config", str(path), "--seed", "0"])
