"""BCI IV 2b configs: shared data sections, 2a settings except what 3 channels force, checks on training data."""

import pytest

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import ARTIFACT_LABEL

CLASSICAL = load_config(REPO_ROOT / "configs" / "classical_2b.yaml")
DEEP = load_config(REPO_ROOT / "configs" / "deep_2b.yaml")
CLASSICAL_2A = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
DEEP_2A = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
SHARED_SECTIONS = ("dataset", "preprocessing", "windows", "artifacts", "evaluation")


def test_shared_sections_are_identical():
    for section in SHARED_SECTIONS:
        assert CLASSICAL[section] == DEEP[section], section


def test_dataset_is_2b_with_the_competition_split():
    ds = CLASSICAL["dataset"]
    assert ds["name"] == "BNCI2014_004"
    assert ds["train_sessions"] == ["0train", "1train", "2train"]
    assert ds["test_sessions"] == ["3test", "4test"]
    assert not set(ds["train_sessions"]) & set(ds["test_sessions"])
    assert ds["subjects"] == list(range(1, 10))
    assert (ds["cue_s"], ds["imagery_end_s"]) == (3.0, 7.0)


def test_preprocessing_and_windows_as_2a():
    for section in ("preprocessing", "windows"):
        assert CLASSICAL[section] == CLASSICAL_2A[section], section


def test_artifact_label_is_the_shared_one():
    assert CLASSICAL["artifacts"]["annotation"] == ARTIFACT_LABEL
    assert set(CLASSICAL["dataset"]["mat_artifacts"]) == set(CLASSICAL["dataset"]["train_sessions"]) | set(
        CLASSICAL["dataset"]["test_sessions"])
    assert set(CLASSICAL["dataset"]["trials_per_run"]) == {"2train", "3test", "4test"}
    assert set(CLASSICAL["dataset"]["trials_per_run"].values()) == {40}


def test_classical_decoders_as_2a_except_csp_components():
    assert CLASSICAL["decoders"]["tangent_space"] == CLASSICAL_2A["decoders"]["tangent_space"]
    csp, csp_2a = CLASSICAL["decoders"]["csp_lda"], CLASSICAL_2A["decoders"]["csp_lda"]
    assert csp["n_components"] == 3 and csp_2a["n_components"] == 8
    assert {k: v for k, v in csp.items() if k != "n_components"} == {k: v for k, v in csp_2a.items()
                                                                     if k != "n_components"}
    assert CLASSICAL["eog_check"]["decoder_overrides"]["eog"]["csp_lda"]["n_components"] == 3


def test_deep_decoders_as_2a():
    for name, params in DEEP["decoders"].items():
        expected = DEEP_2A["decoders"][name] | {"n_threads": 8}
        assert params == expected, name
    assert DEEP["offline"]["seeds"] == [0, 1, 2]


def test_statistics_as_2a_but_on_the_2b_results():
    expected = DEEP_2A["statistics"] | {"classical_results": CLASSICAL["offline"]["output"],
                                   "output_dir": "results/dataset_2b/stats"}
    assert DEEP["statistics"] == expected


@pytest.mark.parametrize("section", ["eog_check", "event_timing_check_screening", "event_timing_check_feedback"])
def test_checks_use_training_sessions_only(section):
    ds = CLASSICAL["dataset"]
    assert set(CLASSICAL[section]["sessions"]) <= set(ds["train_sessions"])


def test_pilot_uses_training_sessions_only():
    ds = DEEP["dataset"]
    assert set(DEEP["pilot"]["sessions"]) <= set(ds["train_sessions"])
    assert DEEP["pilot"]["subjects"] == [ds["subjects"][0]]


def test_outputs_live_under_results_dataset_2b():
    paths = [CLASSICAL["offline"]["output"], CLASSICAL["offline"]["predictions"], CLASSICAL["eog_check"]["output"],
             CLASSICAL["dataset_facts"]["output"], DEEP["offline"]["output"], DEEP["pilot"]["summary_output"],
             DEEP["statistics"]["output_dir"]]
    assert all(p.startswith("results/dataset_2b/") for p in paths)
    assert DEEP["figures"]["fig1"].startswith("figures/dataset_2b/")
