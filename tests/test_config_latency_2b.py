"""The 2b latency and replay configs differ from the 2a ones only in sources, command table and output paths."""

import subprocess

import pytest

from mi_latency.config import REPO_ROOT, load_config, resolve_path

LATENCY_2A = load_config(REPO_ROOT / "configs" / "latency_2a.yaml")
REPLAY_2A = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
LAT = load_config(REPO_ROOT / "configs" / "latency_2b.yaml")
REP = load_config(REPO_ROOT / "configs" / "replay_2b.yaml")
CLASSICAL = load_config(resolve_path(LAT["models"]["classical_config"]))
DEEP = load_config(resolve_path(LAT["models"]["deep_config"]))
CLASSES_2B = ["left_hand", "right_hand"]


def test_sources_are_the_2b_offline_runs():
    models = LAT["models"]
    assert models["classical_config"] == "configs/classical_2b.yaml"
    assert models["deep_config"] == "configs/deep_2b.yaml"
    assert models["decoders"] == LATENCY_2A["models"]["decoders"]
    assert models["reference_predictions"]["classical"] == CLASSICAL["offline"]["predictions"]
    assert models["reference_predictions"]["deep"] == DEEP["offline"]["predictions"]
    assert models["output_dir"] != LATENCY_2A["models"]["output_dir"]
    assert subprocess.run(["git", "check-ignore", "-q", f"{models['output_dir']}/x.pkl"], cwd=REPO_ROOT).returncode == 0


@pytest.mark.parametrize("section", ["timing", "h3"])
def test_protocol_sections_equal_2a_except_output_paths(section):
    ours, theirs = dict(LAT[section]), dict(LATENCY_2A[section])
    ours.pop("outputs", None), theirs.pop("outputs", None)
    assert ours == theirs


def test_main_run_as_2a_with_2b_paths():
    for key in ("seeds", "launches", "model_file"):
        assert LAT["main"][key] == LATENCY_2A["main"][key]
    for key in ("manifest", "refit_check", "output", "raw_output"):
        assert LAT["main"][key].startswith("results/dataset_2b/") and "{seed}" in LAT["main"][key]
    assert all("{launch}" in LAT["main"][key] for key in ("output", "raw_output"))
    assert all(path.startswith("results/dataset_2b/") for path in LAT["h3"]["outputs"].values())
    assert set(LAT["h3"]["outputs"]) == set(LATENCY_2A["h3"]["outputs"])


def test_pilot_is_the_2a_pilot_on_a_2b_training_session():
    pilot, theirs = dict(LAT["pilot"]), dict(LATENCY_2A["pilot"])
    for key in ("output", "raw_output", "report_output", "decision_output"):
        assert pilot.pop(key).startswith("results/dataset_2b/pilot/")
        theirs.pop(key)
    assert pilot.pop("sessions") == ["2train"] and theirs.pop("sessions")
    assert pilot == theirs
    assert set(LAT["pilot"]["sessions"]) <= set(DEEP["dataset"]["train_sessions"])
    assert all(d["validation_runs"] == LAT["pilot"]["timed_runs"] for d in DEEP["decoders"].values())


def test_figure_as_2a_under_figures_dataset_2b():
    ours, theirs = dict(LAT["figures"]), dict(LATENCY_2A["figures"])
    assert ours.pop("fig2").startswith("figures/dataset_2b/") and theirs.pop("fig2")
    assert ours == theirs


def test_replay_models_come_from_the_2b_latency_config():
    assert REP["models"] == {"latency_config": "configs/latency_2b.yaml", "seed": 0}
    assert REP["models"]["seed"] in LAT["main"]["seeds"]
    assert not set(REP) & {"dataset", "preprocessing", "windows", "decoders", "timing", "main"}


def test_replay_fast_mode_and_scoring_as_2a_on_the_2b_test_sessions():
    fast, theirs = dict(REP["fast_mode"]), dict(REPLAY_2A["fast_mode"])
    assert fast.pop("sessions") == DEEP["dataset"]["test_sessions"] and theirs.pop("sessions")
    for key in ("output", "decisions_output", "accuracy_output"):
        assert fast.pop(key).startswith("results/dataset_2b/") and theirs.pop(key)
    assert fast == theirs
    assert REP["scoring"] == REPLAY_2A["scoring"]
    assert REP["stages"] == REPLAY_2A["stages"] and REP["stage_delays"] == REPLAY_2A["stage_delays"]


def test_replay_transport_as_2a_with_one_command_per_2b_class():
    ours, theirs = dict(REP["replay"]), dict(REPLAY_2A["replay"])
    commands = ours.pop("commands")
    assert set(commands) == set(CLASSES_2B) and len(set(commands.values())) == len(CLASSES_2B)
    assert all(commands[c] == REPLAY_2A["replay"]["commands"][c] for c in CLASSES_2B)
    theirs.pop("commands")
    assert ours == theirs


def test_no_real_time_night_on_2b_and_settings_otherwise_as_2a():
    ours, theirs = dict(REP["realtime"]), dict(REPLAY_2A["realtime"])
    assert ours.pop("nights") == {} and ours.pop("rows_from_night") == {}
    theirs.pop("nights"), theirs.pop("rows_from_night")
    for key in ("output", "raw_output"):
        assert ours.pop(key).startswith("results/dataset_2b/") and theirs.pop(key)
    assert ours == theirs
    assert REP["realtime"]["buffer_s"] >= max(DEEP["windows"]["lengths_s"])


def test_output_paths_are_distinct_and_new():
    outputs = [LAT["main"][k] for k in ("manifest", "refit_check", "output", "raw_output")]
    outputs += list(LAT["h3"]["outputs"].values())
    outputs += [REP["fast_mode"][k] for k in ("output", "decisions_output", "accuracy_output")]
    assert len(set(outputs)) == len(outputs)
    assert not set(outputs) & ({LATENCY_2A["main"][k] for k in ("manifest", "refit_check", "output", "raw_output")}
                               | set(LATENCY_2A["h3"]["outputs"].values()))
