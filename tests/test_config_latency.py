"""The latency benchmark config refits the models from the configs whose results it reproduces."""

import subprocess

from mi_latency.config import REPO_ROOT, load_config, resolve_path

LATENCY = load_config(REPO_ROOT / "configs" / "latency_2a.yaml")
CLASSICAL = load_config(resolve_path(LATENCY["models"]["classical_config"]))
DEEP = load_config(resolve_path(LATENCY["models"]["deep_config"]))
SHARED_SECTIONS = ("dataset", "preprocessing", "windows")


def test_source_configs_are_the_reported_ones():
    assert LATENCY["models"]["classical_config"] == "configs/classical_2a.yaml"
    assert LATENCY["models"]["deep_config"] == "configs/deep_2a.yaml"


def test_source_configs_share_data_preprocessing_and_windows():
    for section in SHARED_SECTIONS:
        assert CLASSICAL[section] == DEEP[section], section


def test_no_data_or_decoder_settings_repeated_here():
    assert not set(LATENCY) & (set(SHARED_SECTIONS) | {"decoders"})


def test_every_decoder_comes_from_its_source_config():
    decoders = LATENCY["models"]["decoders"]
    assert len(decoders) == len(set(decoders)) == 4
    assert set(decoders) == set(CLASSICAL["decoders"]) | set(DEEP["decoders"])


def test_reference_predictions_are_the_reported_runs():
    refs = LATENCY["models"]["reference_predictions"]
    assert refs["classical"] == CLASSICAL["offline"]["predictions"]
    assert refs["deep"] == DEEP["offline"]["predictions"]


def test_timing_values():
    timing = LATENCY["timing"]
    # frozen by the pilot from the provisional 100 / 1000
    assert (timing["warmup_calls"], timing["timed_calls"]) == (400, 8000)
    assert timing["percentiles"] == [50, 95, 99]
    assert timing["primary_path"] in timing["paths"] == ["decide", "wrapper"]
    assert timing["primary_thread_setting"] == "single"
    assert timing["require_ac_power"] is True


def test_enough_timed_calls_for_the_highest_percentile():
    tail_calls = LATENCY["timing"]["timed_calls"] * (100 - max(LATENCY["timing"]["percentiles"])) / 100
    assert tail_calls >= 10


def test_thread_settings():
    settings = LATENCY["timing"]["thread_settings"]
    assert settings["single"] == {"n_threads": 1, "pinned_cpu": settings["single"]["pinned_cpu"]}
    assert isinstance(settings["single"]["pinned_cpu"], int) and settings["single"]["pinned_cpu"] > 0
    assert {d["n_threads"] for d in DEEP["decoders"].values()} == {settings["multi"]["n_threads"]}
    assert settings["multi"]["pinned_cpu"] is None


def test_pilot_uses_the_training_session_only():
    pilot = LATENCY["pilot"]
    assert set(pilot["sessions"]) <= set(DEEP["dataset"]["train_sessions"])
    assert not set(pilot["sessions"]) & set(DEEP["dataset"]["test_sessions"])
    assert set(pilot["decoders"]) <= set(LATENCY["models"]["decoders"])
    assert set(pilot["windows_s"]) <= set(DEEP["windows"]["lengths_s"])
    # the timed run is the deep decoders' validation run, so no pilot model trains on it
    assert all(d["validation_runs"] == pilot["timed_runs"] for d in DEEP["decoders"].values())


def test_pilot_rules():
    pilot = LATENCY["pilot"]
    assert (pilot["repeats"], pilot["warmup_check_calls"]) == (3, 100)
    assert (pilot["warmup_tolerance"], pilot["p99_repeat_tolerance"], pilot["max_main_run_hours"]) == (0.05, 0.10, 4.0)
    assert pilot["warmup_check_calls"] < LATENCY["timing"]["timed_calls"]
    assert pilot["warmup_check_gates"] is False  # reported, not a gate


MAIN_OUTPUTS = ("manifest", "refit_check", "output", "raw_output")


def test_outputs_are_new_files_in_results_latency_2a():
    pilot = [LATENCY["pilot"][key] for key in ("output", "raw_output", "report_output", "decision_output")]
    main = [LATENCY["main"][key] for key in MAIN_OUTPUTS]
    outputs = [*pilot, *main]
    assert all(path.startswith("results/latency_2a/") for path in outputs)
    assert len(set(outputs)) == len(outputs)
    assert all("{warmup}" in path and "{timed}" in path for path in pilot)
    assert all("{repeat}" in LATENCY["pilot"][key] for key in ("output", "raw_output"))
    assert all("{seed}" in path for path in main)
    assert all("{launch}" in LATENCY["main"][key] for key in ("output", "raw_output"))
    assert LATENCY["main"]["seeds"] == [0]


def test_two_launches_on_one_set_of_model_files():
    assert LATENCY["main"]["launches"] == 2
    fields = ("{subject}", "{decoder}", "{window_s}", "{seed}")
    assert all(field in LATENCY["main"]["model_file"] for field in fields)
    assert "/" not in LATENCY["main"]["model_file"]  # a name inside models.output_dir


def test_model_dir_is_git_ignored():
    model_dir = LATENCY["models"]["output_dir"]
    result = subprocess.run(["git", "check-ignore", "-q", f"{model_dir}/x.pt"], cwd=REPO_ROOT)
    assert result.returncode == 0
