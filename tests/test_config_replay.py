"""The replay config: models and data only through the latency config, its step, consumer, budget and outputs."""

import pandas as pd
import pytest

from mi_latency.config import REPO_ROOT, load_config, resolve_path
from mi_latency.scripts.replay_budget import final_nights

REPLAY = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
LATENCY = load_config(resolve_path(REPLAY["models"]["latency_config"]))
DATA = load_config(resolve_path(LATENCY["models"]["deep_config"]))
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]  # MOABB event names
SECTIONS_NOT_REPEATED = ("dataset", "preprocessing", "windows", "decoders", "models.decoders", "timing", "main")


def test_models_come_from_the_latency_config_only():
    assert REPLAY["models"]["latency_config"] == "configs/latency_2a.yaml"
    assert REPLAY["models"]["seed"] in LATENCY["main"]["seeds"]
    assert not set(REPLAY) & set(SECTIONS_NOT_REPEATED)
    assert set(REPLAY["models"]) == {"latency_config", "seed"}


def test_step_is_a_whole_number_of_samples():
    sfreq = pd.read_csv(resolve_path(REPLAY["budget"]["filter_delay"]))["sfreq_hz"].unique()
    assert len(sfreq) == 1
    step_samples = REPLAY["replay"]["step_ms"] * sfreq[0] / 1000
    assert REPLAY["replay"]["step_ms"] == 100
    assert step_samples == int(step_samples) == 25


def test_transport_settings():
    replay = REPLAY["replay"]
    assert replay["chunk_samples"] == 1
    assert replay["channel_format"] == "double64"
    assert replay["eeg_stream"]["name"] != replay["command_stream"]["name"]


def test_one_command_per_class():
    commands = REPLAY["replay"]["commands"]
    assert set(commands) == set(CLASSES)
    assert len(set(commands.values())) == len(CLASSES)


def test_fast_mode_replays_the_test_session_with_all_runs():
    fast = REPLAY["fast_mode"]
    assert fast["sessions"] == DATA["dataset"]["test_sessions"]
    assert fast["runs"] == "all"
    assert fast["equivalence"]["rtol"] == 0.0
    assert 0 < fast["equivalence"]["atol"] <= 1e-9


def test_scoring_bin_is_the_step():
    assert REPLAY["scoring"]["time_bin_s"] * 1000 == REPLAY["replay"]["step_ms"]


REPEATED = [5, 5, 8, 9]  # subjects re-run after a disturbed machine state


def test_realtime_runs_and_nights_fixed_a_priori():
    realtime = REPLAY["realtime"]
    assert realtime["runs"] == [0]
    nights = [subject for subjects in realtime["nights"].values() for subject in subjects]
    assert sorted(set(nights)) == DATA["dataset"]["subjects"]
    assert sorted(nights) == sorted(DATA["dataset"]["subjects"] + REPEATED)
    assert realtime["require_ac_power"] is True
    assert realtime["buffer_s"] >= max(DATA["windows"]["lengths_s"])
    assert realtime["pull_timeout_s"] > 0
    assert realtime["record_processor_performance"] is True


def test_consumer_is_the_primary_thread_setting_on_another_core_than_the_producer():
    consumer = REPLAY["realtime"]["consumer"]
    primary = LATENCY["timing"]["thread_settings"][LATENCY["timing"]["primary_thread_setting"]]
    assert consumer == primary
    producer = REPLAY["realtime"]["producer_cpu"]
    assert producer not in (consumer["pinned_cpu"], consumer["pinned_cpu"] ^ 1)  # not the core, not its SMT sibling
    assert producer // 2 != consumer["pinned_cpu"] // 2  # different physical core under the 2k / 2k+1 numbering


def test_stage_order():
    stages = REPLAY["stages"]
    assert stages[0] == "t_nominal" and stages[-1] == "t_command_received"
    assert stages.index("t_decide_start") + 1 == stages.index("t_decide_end")
    assert len(set(stages)) == len(stages) == 9


def test_budget_allowance_covers_the_pass_band_group_delay():
    delay = pd.read_csv(resolve_path(REPLAY["budget"]["filter_delay"]))
    band = DATA["preprocessing"]["band_hz"]
    in_band = delay[(delay["freq_hz"] >= band[0]) & (delay["freq_hz"] <= band[1])]
    assert REPLAY["budget"]["filter_delay_allowance_ms"] >= in_band["group_delay_ms"].max()
    assert REPLAY["budget"]["filter_delay_allowance_ms"] - in_band["group_delay_ms"].max() < 1


def test_budget_numbers():
    budget = REPLAY["budget"]
    assert budget["percentiles"] == LATENCY["timing"]["percentiles"]
    assert budget["step_wait_ms"] == [0, REPLAY["replay"]["step_ms"]]
    assert budget["reference_bands_ms"] == {"strict": [100, 300], "lenient": [1500, 2000]}


def test_consistency_reads_the_latency_benchmark_rows():
    consistency = REPLAY["consistency"]
    assert consistency["latency_rows"] == LATENCY["main"]["output"]
    assert consistency["launches"] == list(range(1, LATENCY["main"]["launches"] + 1))
    assert consistency["thread_setting"] == LATENCY["timing"]["primary_thread_setting"]
    assert consistency["path"] == LATENCY["timing"]["primary_path"]


def test_pilot_uses_the_training_session_only():
    pilot = REPLAY["pilot"]
    assert set(pilot["sessions"]) <= set(DATA["dataset"]["train_sessions"])
    assert not set(pilot["sessions"]) & set(DATA["dataset"]["test_sessions"])
    assert pilot["decoders"] == LATENCY["pilot"]["decoders"]
    assert pilot["windows_s"] == LATENCY["pilot"]["windows_s"]
    assert pilot["replayed_runs"] == LATENCY["pilot"]["timed_runs"]
    assert all(d["validation_runs"] == pilot["replayed_runs"] for d in DATA["decoders"].values())


OUTPUT_KEYS = {"fast_mode": ("output", "decisions_output", "accuracy_output"), "realtime": ("output", "raw_output"),
               "budget": ("cells_output", "output", "rule_output"), "consistency": ("output", "summary_output"),
               "pilot": ("output", "raw_output", "manifest")}
WRITTEN = {"fast_mode", "pilot", "realtime", "budget", "consistency"}


@pytest.mark.parametrize("section", sorted(OUTPUT_KEYS))
def test_outputs_are_new_files_in_results_replay_2a(section):
    for key in OUTPUT_KEYS[section]:
        path = REPLAY[section][key]
        assert path.startswith("results/replay_2a/"), path
        assert "{seed}" in path, path
        if section not in WRITTEN:
            assert not resolve_path(path.format(seed=REPLAY["models"]["seed"], night=1)).exists()


def test_all_output_paths_are_distinct():
    outputs = [REPLAY[section][key] for section, keys in OUTPUT_KEYS.items() for key in keys]
    outputs += [REPLAY["figures"]["fig3"]]
    assert len(set(outputs)) == len(outputs)
    assert all("{night}" in REPLAY["realtime"][key] for key in OUTPUT_KEYS["realtime"])
    assert REPLAY["figures"]["fig3"].startswith("figures/replay_2a/")



def test_outlet_pacing_settings():
    outlet = REPLAY["realtime"]["outlet"]
    assert outlet == {"lead_s": 2.0, "spin_margin_ms": 1.0, "handshake_timeout_s": 30, "index_channel": True,
                      "max_buffered_s": 360}
    assert outlet["spin_margin_ms"] < REPLAY["replay"]["step_ms"]


def test_streams_have_distinct_identities():
    eeg, command = REPLAY["replay"]["eeg_stream"], REPLAY["replay"]["command_stream"]
    assert set(eeg) == set(command) == {"name", "type", "source_id"}
    assert eeg["source_id"] != command["source_id"]


def test_end_command_is_not_an_arm_command():
    assert REPLAY["realtime"]["end_command"] not in REPLAY["replay"]["commands"].values()


def test_timeouts_cover_the_waits_they_bound():
    realtime = REPLAY["realtime"]
    longest_window_s = max(DATA["windows"]["lengths_s"])
    # the stub's first command comes after the consumer has found the outlet, the lead and a full window
    assert realtime["command_timeout_s"] > realtime["resolve_timeout_s"] + realtime["outlet"]["lead_s"] + longest_window_s
    assert realtime["resolve_timeout_s"] > 0 and realtime["outlet"]["handshake_timeout_s"] > 0
    assert 0 < realtime["poll_interval_s"] < realtime["join_margin_s"]
    assert realtime["inlet_max_buflen_s"] >= realtime["outlet"]["lead_s"] + longest_window_s


def test_pacing_percentiles():
    assert REPLAY["realtime"]["pacing_percentiles"] == [50, 99]


def test_temporary_logs_are_git_ignored():
    tmp = REPLAY["realtime"]["tmp_dir"]
    assert tmp.startswith("results/replay_2a/")
    ignored = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert tmp.rstrip("/") + "/" in ignored


def test_rows_from_night_is_the_last_night_listing_each_subject():
    realtime = REPLAY["realtime"]
    assert sorted(realtime["rows_from_night"]) == DATA["dataset"]["subjects"]
    assert realtime["rows_from_night"] == final_nights(realtime["nights"])


def test_budget_stages_are_the_measured_pieces_of_the_total_in_order():
    budget, delays, stamps = REPLAY["budget"], REPLAY["stage_delays"], REPLAY["stages"]
    assert budget["total_stage"] == "total" and budget["total_stage"] not in budget["stages"]
    assert set(budget["stages"]) | {budget["total_stage"]} == set(delays)
    assert "inference" in budget["stages"] and REPLAY["figures"]["fig3_decoder_stage"] in budget["stages"]
    first, last = delays[budget["total_stage"]]
    starts = [stamps.index(delays[s][0]) for s in budget["stages"]]
    ends = [stamps.index(delays[s][1]) for s in budget["stages"]]
    assert all(stamps.index(first) <= a < b <= stamps.index(last) for a, b in zip(starts, ends))
    assert all(b <= a for b, a in zip(ends, starts[1:]))


def test_stage_delays():
    delays, stages = REPLAY["stage_delays"], REPLAY["stages"]
    assert set(delays) == {"transport", "filter", "window_copy", "inference", "command_transport", "total"}
    for first, second in delays.values():
        assert stages.index(first) < stages.index(second)
    assert delays["total"] == [stages[0], stages[-1]]  # measured from the nominal time (coordinated omission)


def test_pilot_models_are_git_ignored_and_new():
    pilot = REPLAY["pilot"]
    assert pilot["model_dir"].startswith("models/")
    assert "models/" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert pilot["model_dir"] != LATENCY["models"]["output_dir"]
    assert all(f"{{{key}}}" in pilot["model_file"] for key in ("subject", "decoder", "window_s", "seed"))
