"""Script-level behaviour that needs no data."""

import numpy as np
import pytest
import yaml

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.erd import SubjectERD
from mi_latency.preprocessing import design_bandpass, group_delay_s
from mi_latency.scripts import check_erd_reference, check_event_timing, erd_lateralization, plot_erd, plot_erd_map
from mi_latency.scripts.dataset_facts import count_annotations, onset_and_spacing

SANITY_CONFIG = REPO_ROOT / "configs" / "sanity_2a.yaml"


def config_with(tmp_path, section: str, sessions: list[str]) -> str:
    config = load_config(SANITY_CONFIG)
    config[section]["sessions"] = sessions
    config["dataset"]["data_dir"] = str(tmp_path / "no-data")
    for part in config.values():
        if isinstance(part, dict):
            for key in ("output", "figure"):
                if key in part:
                    part[key] = str(tmp_path / f"{key}-{id(part)}")
    config["erd"]["pre_tone_reference"]["figure"] = str(tmp_path / "pretone.png")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


@pytest.fixture
def no_data_loading(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("data was loaded although a test session was requested")

    monkeypatch.setattr(plot_erd, "load_runs", refuse)
    monkeypatch.setattr(check_event_timing, "load_runs", refuse)


@pytest.mark.parametrize("script", [plot_erd, plot_erd_map, check_erd_reference, erd_lateralization])
def test_erd_scripts_refuse_test_session(tmp_path, no_data_loading, script):
    with pytest.raises(ValueError, match="test-only"):
        script.main(["--config", config_with(tmp_path, "erd", ["1test"]), "--seed", "0"])


def test_event_timing_refuses_test_session(tmp_path, no_data_loading):
    with pytest.raises(ValueError, match="test-only"):
        check_event_timing.main(["--config", config_with(tmp_path, "event_timing_check", ["0train", "1test"]), "--seed", "0"])


def test_event_timing_unknown_section_is_refused(tmp_path, no_data_loading):
    with pytest.raises(KeyError, match="no section"):
        check_event_timing.main(["--config", config_with(tmp_path, "event_timing_check", ["0train"]), "--seed", "0",
                                 "--section", "nope"])


def test_safe_config_redirects_all_outputs(tmp_path):
    config = load_config(config_with(tmp_path, "erd", ["0train"]))
    paths = [part[key] for part in config.values() if isinstance(part, dict) for key in ("output", "figure") if key in part]
    paths += [config["erd"]["pre_tone_reference"]["figure"], config["dataset"]["data_dir"]]
    assert paths and all(str(tmp_path) in p for p in paths)


# --- dataset_facts helpers ---------------------------------------------------


class FakeRaw:
    def __init__(self, descriptions):
        self.annotations = type("A", (), {"description": np.array(descriptions)})()


def test_count_annotations():
    runs = [FakeRaw(["bnci_artifact", "left_hand", "bnci_artifact"]), FakeRaw([]), FakeRaw(["bnci_artifact"])]
    assert count_annotations(runs, "bnci_artifact") == 3
    assert count_annotations(runs, "other") == 0
    assert count_annotations([], "bnci_artifact") == 0


def test_onset_and_spacing():
    facts = onset_and_spacing([np.array([1.0, 9.0, 16.6]), np.array([0.8, 9.2]), np.array([])])
    assert facts["first_trial_onset_min_s"] == pytest.approx(0.8)
    assert facts["trial_spacing_min_s"] == pytest.approx(7.6)
    assert facts["trial_spacing_max_s"] == pytest.approx(8.4)


def test_onset_and_spacing_median_and_gap_count():
    facts = onset_and_spacing([np.array([1.0, 9.0, 17.0, 40.0]), np.array([0.8, 9.2])], gap_threshold_s=15)
    assert facts["trial_spacing_median_s"] == pytest.approx(8.2)
    assert facts["n_gaps_over_15s"] == 1
    assert "n_gaps_over_15s" not in onset_and_spacing([np.array([1.0, 9.0])])
    with pytest.raises(ValueError, match="positive"):
        onset_and_spacing([np.array([1.0, 9.0])], gap_threshold_s=0)


def test_onset_and_spacing_single_trial_has_no_spacing():
    facts = onset_and_spacing([np.array([2.0])])
    assert facts["first_trial_onset_min_s"] == 2.0
    assert np.isnan(facts["trial_spacing_min_s"]) and np.isnan(facts["trial_spacing_median_s"])


def test_onset_and_spacing_no_trials():
    with pytest.raises(ValueError):
        onset_and_spacing([np.array([]), np.array([])])


# --- plot_erd helpers --------------------------------------------------------


def test_band_delay_ms_matches_group_delay():
    expected = group_delay_s(design_bandpass(8, 12, 4, 250.0), 250.0, [10.0])[0] * 1000
    assert plot_erd.band_delay_ms((8, 12), 4, 250.0) == pytest.approx(expected)


def contralateral_epochs(drop_channel: int, n_trials: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    times = np.arange(0, 4, 0.004)
    amp = np.ones((2, times.size))
    amp[drop_channel, times >= 2] = 0.5
    phases = rng.uniform(0, 2 * np.pi, (n_trials, 1, 1))
    noise = 1 + 0.1 * rng.standard_normal((n_trials, 2, times.size))
    return times, amp * np.sin(2 * np.pi * 10 * times + phases) * noise


def lateralization_rows(n_resamples: int = 300) -> dict[str, dict]:
    times, right = contralateral_epochs(drop_channel=0)  # right hand -> C3 drops
    _, left = contralateral_epochs(drop_channel=1, seed=1)  # left hand -> C4 drops
    res = SubjectERD(curves={}, epochs={"left_hand": left, "right_hand": right}, times=times,
                     channels=["C3", "C4"], n_trials={"left_hand": 60, "right_hand": 60})
    rows = erd_lateralization.lateralization(res, ["C3", "C4"], (0.5, 1.5), (2.5, 3.5), n_resamples, 95,
                                             np.random.default_rng(0))
    return {row["class"]: row for row in rows}


def test_lateralization_sign_and_interval():
    rows = lateralization_rows()
    right_row, left_row = rows["right_hand"], rows["left_hand"]
    assert right_row["erd_difference_percent"] == pytest.approx(-75, abs=5)
    assert right_row["ci_low"] <= right_row["erd_difference_percent"] <= right_row["ci_high"] < 0
    assert left_row["erd_difference_percent"] == pytest.approx(75, abs=5)
    assert 0 < left_row["ci_low"] <= left_row["erd_difference_percent"] <= left_row["ci_high"]
    assert right_row["difference"] == "C3 - C4"
    assert right_row["erd_first_percent"] == pytest.approx(-75, abs=5)


def test_verdicts():
    rows = lateralization_rows()
    assert erd_lateralization.verdict(rows["right_hand"]) == "contralateral"
    assert erd_lateralization.verdict(rows["left_hand"]) == "contralateral"
    assert erd_lateralization.verdict({"class": "right_hand", "ci_low": 2.0, "ci_high": 9.0}) == "ipsilateral"
    assert erd_lateralization.verdict({"class": "left_hand", "ci_low": -3.0, "ci_high": 4.0}) == "unclear"
    assert erd_lateralization.verdict({"class": "left_hand", "ci_low": 0.0, "ci_high": 4.0}) == "unclear"
    assert erd_lateralization.verdict({"class": "feet", "ci_low": 1.0, "ci_high": 4.0}) == "no expectation"


def test_lateralization_is_reproducible_with_seed():
    assert lateralization_rows(50) == lateralization_rows(50)
