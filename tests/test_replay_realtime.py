"""Tests for the real-time replay orchestration."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psutil
import pytest

from mi_latency.config import REPO_ROOT, load_config, resolve_path
from mi_latency.replay import realtime as rt
from mi_latency.replay.actuator import run_actuator
from mi_latency.replay.inlet import run_consumer
from mi_latency.replay.outlet import run_outlet
from mi_latency.replay.process import (RealtimeSettings, StreamName, performance, pin_to_cpu, process_state,
                                       read_log, tmp_dir, wait_for_departure, write_log)

REPLAY_CONFIG = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
SETTINGS = RealtimeSettings.from_config(REPLAY_CONFIG)
SFREQ, STEP = 250.0, 25
CELL = rt.Cell(subject=3, decoder="csp_lda", window_s=0.5, run=0)
PERCENTILES = REPLAY_CONFIG["budget"]["percentiles"]
PACING = REPLAY_CONFIG["realtime"]["pacing_percentiles"]


# --- settings and process helpers --------------------------------------------------------------------------------

def test_settings_come_from_the_config():
    outlet = REPLAY_CONFIG["realtime"]["outlet"]
    assert SETTINGS.eeg == StreamName(**REPLAY_CONFIG["replay"]["eeg_stream"])
    assert SETTINGS.commands.name == REPLAY_CONFIG["replay"]["command_stream"]["name"]
    assert SETTINGS.spin_margin_s == outlet["spin_margin_ms"] / 1000 and SETTINGS.lead_s == outlet["lead_s"]
    assert SETTINGS.index_channel is True and SETTINGS.chunk_samples == REPLAY_CONFIG["replay"]["chunk_samples"]
    assert (SETTINGS.consumer_threads, SETTINGS.consumer_cpu) == (1, 2) and SETTINGS.producer_cpu == 6
    assert SETTINGS.pull_timeout_s == REPLAY_CONFIG["realtime"]["pull_timeout_s"]
    assert tmp_dir(REPLAY_CONFIG) == resolve_path(REPLAY_CONFIG["realtime"]["tmp_dir"])


def test_an_end_command_that_is_also_an_arm_command_is_refused():
    config = deepcopy(REPLAY_CONFIG)
    config["realtime"]["end_command"] = next(iter(config["replay"]["commands"].values()))
    with pytest.raises(ValueError, match="also an arm command"):
        RealtimeSettings.from_config(config)


def test_log_round_trip_with_text_arrays_and_numpy_scalars(tmp_path):
    arrays = {"t": np.array([1.5, np.nan]), "label": np.array(["feet", "tongue"]), "n": np.arange(2)}
    info = {"model_sha256": "ab", "count": np.int64(3), "label": np.str_("feet"), "none": None, "ok": True}
    write_log(tmp_path / "sub" / "log.npz", arrays, info)
    back, back_info = read_log(tmp_path / "sub" / "log.npz")
    np.testing.assert_array_equal(back["t"], arrays["t"])
    assert list(back["label"]) == ["feet", "tongue"] and back["n"].dtype == arrays["n"].dtype
    assert back_info == {"model_sha256": "ab", "count": 3, "label": "feet", "none": None, "ok": True}


def test_a_log_is_never_overwritten_and_the_info_key_is_reserved(tmp_path):
    write_log(tmp_path / "log.npz", {"t": np.zeros(1)}, {})
    with pytest.raises(FileExistsError):
        write_log(tmp_path / "log.npz", {"t": np.zeros(1)}, {})
    with pytest.raises(ValueError, match="reserved"):
        write_log(tmp_path / "other.npz", {"_info": np.zeros(1)}, {})
    with pytest.raises(TypeError, match="not JSON serialisable"):
        write_log(tmp_path / "third.npz", {}, {"x": object()})


class StepClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_wait_for_departure_returns_when_the_peer_leaves_or_the_timeout_passes():
    clock, polls = StepClock(), iter([True, True, False])
    assert wait_for_departure(lambda: next(polls), 10.0, 0.5, clock, clock.sleep) is True
    assert clock.now == 1.0
    clock = StepClock()
    assert wait_for_departure(lambda: True, 2.0, 0.5, clock, clock.sleep) is False
    assert clock.now == 2.0
    assert wait_for_departure(lambda: False, 0.0, 0.5, clock, clock.sleep) is True


def test_pin_to_cpu_and_the_recorded_affinity():
    process = psutil.Process()
    before = process.cpu_affinity()
    try:
        pin_to_cpu(before[-1])
        assert process.cpu_affinity() == [before[-1]]
        assert process_state()["affinity"] == str(before[-1])
    finally:
        process.cpu_affinity(before)
    with pytest.raises(ValueError, match="not in this process's affinity"):
        pin_to_cpu(max(before) + 1000)


def test_process_state_and_performance_reading():
    state = process_state()
    assert {"cpu_model", "power_plan", "on_ac_power", "git_commit", "affinity"} <= set(state)
    with performance(False, None) as reading:
        pass
    assert reading == {}
    with performance(True, None) as reading:
        sum(range(1000))
    assert {"cpu_perf_total_pct", "cpu_nominal_mhz", "cpu_perf_pinned_pct"} == set(reading)


# --- process supervision (fake runner) ---------------------------------------------------------------------------

class FakeTime:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeHandle:
    def __init__(self, time: FakeTime, exit_at: float, code: int):
        self.time, self.exit_at, self.code, self.terminated = time, exit_at, code, False

    def is_alive(self):
        return not self.terminated and self.time.now < self.exit_at

    @property
    def exitcode(self):
        return -15 if self.terminated else (None if self.is_alive() else self.code)

    def join(self, timeout=None):
        if self.is_alive():
            self.time.now = min(self.exit_at, self.time.now + (timeout or 0.0))

    def terminate(self):
        self.terminated = True


def fake_runner(plan, time, started, handles):
    def runner(target, spec, name):
        started.append((name, target))
        if plan[name] is None:
            raise OSError(f"cannot start {name}")
        handles[name] = FakeHandle(time, *plan[name])
        return handles[name]
    return runner


JOBS = [(rt.ACTUATOR, run_actuator, None), (rt.CONSUMER, run_consumer, None), (rt.OUTLET, run_outlet, None)]


def supervise(plan, timeout_s=50.0):
    time, started, handles = FakeTime(), [], {}
    try:
        wall = rt.run_processes(JOBS, fake_runner(plan, time, started, handles), timeout_s, 0.5, clock=time)
    except rt.ProcessFailure as error:
        return error, started, handles
    return wall, started, handles


def test_processes_start_actuator_consumer_outlet_and_all_finish():
    wall, started, handles = supervise({rt.ACTUATOR: (3.0, 0), rt.CONSUMER: (2.5, 0), rt.OUTLET: (2.0, 0)})
    assert [name for name, _ in started] == list(rt.START_ORDER) == ["actuator", "consumer", "outlet"]
    assert [target for _, target in started] == [run_actuator, run_consumer, run_outlet]
    assert wall == 3.0 and not any(h.terminated for h in handles.values())


def test_a_failing_process_terminates_the_others():
    error, _, handles = supervise({rt.ACTUATOR: (30.0, 0), rt.CONSUMER: (1.0, 1), rt.OUTLET: (30.0, 0)})
    assert isinstance(error, rt.ProcessFailure) and "consumer (exit code 1)" in str(error)
    assert handles[rt.ACTUATOR].terminated and handles[rt.OUTLET].terminated
    assert not handles[rt.CONSUMER].terminated


def test_an_overrunning_cell_is_terminated():
    error, _, handles = supervise({role: (100.0, 0) for role in rt.START_ORDER}, timeout_s=5.0)
    assert "still running after 5 s: actuator, consumer, outlet" in str(error)
    assert all(h.terminated for h in handles.values())


def test_a_process_that_cannot_start_stops_the_ones_already_started():
    time, started, handles = FakeTime(), [], {}
    plan = {rt.ACTUATOR: (10.0, 0), rt.CONSUMER: (10.0, 0), rt.OUTLET: None}
    with pytest.raises(OSError, match="cannot start outlet"):
        rt.run_processes(JOBS, fake_runner(plan, time, started, handles), 50.0, 0.5, clock=time)
    assert handles[rt.ACTUATOR].terminated and handles[rt.CONSUMER].terminated


@pytest.mark.parametrize("timeout_s, poll_s", [(0.0, 0.5), (5.0, 0.0)])
def test_supervision_arguments(timeout_s, poll_s):
    with pytest.raises(ValueError):
        rt.run_processes(JOBS, lambda *a: None, timeout_s, poll_s)


# --- constructed logs ----------------------------------------------------------------------------------------------

N_SAMPLES = 201
ENDS = np.array([124, 149, 174, 199])
INFERENCE_S = np.array([0.001, 0.002, 0.004, 0.150])  # the last one overruns the 100 ms step: backlog
STAGE_DELAYS = REPLAY_CONFIG["stage_delays"]


def make_logs(lost=(), pacing_us=None, t0=10.0, consumer_stamps=None):
    stamps = t0 + np.arange(N_SAMPLES) / SFREQ
    pacing = np.zeros(N_SAMPLES) if pacing_us is None else np.asarray(pacing_us) * 1e-6
    t_pushed = stamps + pacing
    t_nominal = stamps[ENDS] if consumer_stamps is None else consumer_stamps
    t_pulled = t_pushed[ENDS] + 0.0002
    t_filtered = t_pulled + 0.0001
    t_window = t_filtered + 0.00005
    t_start = t_window + 0.00001
    t_end = t_start + INFERENCE_S
    t_command = t_end + 0.00002
    labels = np.array(["feet", "tongue", "feet", "left_hand"])
    commands = np.array([REPLAY_CONFIG["replay"]["commands"][label] for label in labels])
    consumer = {"end_sample": ENDS, "y_pred": labels, "command": commands, "t_nominal": t_nominal,
                "t_pulled": t_pulled, "t_filtered": t_filtered, "t_window": t_window, "t_decide_start": t_start,
                "t_decide_end": t_end, "t_command_pushed": t_command}
    kept = np.array([i not in lost for i in range(len(ENDS))])
    actuator = {"command": commands[kept], "t_command_pushed": t_command[kept],
                "t_command_received": t_command[kept] + 0.0003}
    machine = {"cpu_model": "test cpu", "git_commit": "abc", "pkg_numpy": "2", "affinity": "6",
               "cpu_perf_pinned_pct": 99.0}
    return {rt.OUTLET: ({"stamp": stamps, "t_pushed": t_pushed, "deadline": stamps},
                        machine | {"t0": t0, "n_samples": N_SAMPLES, "chunk_samples": 1, "consumer_left": True}),
            rt.CONSUMER: (consumer, machine | {"affinity": "2", "model_sha256": "f00d", "n_samples": N_SAMPLES,
                                               "n_received": N_SAMPLES - 1, "timed_out": True, "error": None}),
            rt.ACTUATOR: (actuator, machine | {"ended": True, "n_commands": int(kept.sum())})}


def merged(logs=None):
    return rt.merge_logs(logs or make_logs(), CELL, SFREQ, STEP, REPLAY_CONFIG["stages"], STAGE_DELAYS)


def test_merge_gives_one_row_per_decision_with_every_stamp_and_the_stage_delays():
    raw = merged()
    assert len(raw) == len(ENDS) and list(raw["decision"]) == [0, 1, 2, 3]
    assert list(raw.columns[:5]) == ["subject", "decoder", "window_s", "run", "decision"]
    assert set(REPLAY_CONFIG["stages"]) <= set(raw.columns)
    assert (raw[["subject", "decoder", "window_s", "run"]] == pd.Series({"subject": 3, "decoder": "csp_lda",
                                                                         "window_s": 0.5, "run": 0})).all().all()
    np.testing.assert_allclose(raw["transport_ms"], 0.2, atol=1e-9)
    np.testing.assert_allclose(raw["filter_ms"], 0.1, atol=1e-9)
    np.testing.assert_allclose(raw["window_copy_ms"], 0.05, atol=1e-9)
    np.testing.assert_allclose(raw["inference_ms"], INFERENCE_S * 1000, atol=1e-9)
    np.testing.assert_allclose(raw["command_transport_ms"], 0.3, atol=1e-9)
    expected_total = 0.2 + 0.1 + 0.05 + 0.01 + INFERENCE_S * 1000 + 0.02 + 0.3
    np.testing.assert_allclose(raw["total_ms"], expected_total, atol=1e-9)
    assert list(raw["backlog"]) == [False, False, False, True]
    assert not raw["command_lost"].any()


def test_t_pushed_is_taken_from_the_outlet_log_by_sample_index():
    pacing = np.arange(N_SAMPLES, dtype=float)  # µs: sample n pushed n µs late
    raw = merged(make_logs(pacing_us=pacing))
    np.testing.assert_allclose(raw["t_pushed"] - raw["t_nominal"], ENDS * 1e-6, atol=1e-12)


def test_a_lost_command_is_marked_and_counted():
    raw = merged(make_logs(lost=(2,)))
    assert list(raw["command_lost"]) == [False, False, True, False]
    assert np.isnan(raw.loc[2, "t_command_received"]) and np.isnan(raw.loc[2, "command_transport_ms"])


def test_stamps_that_are_not_the_nominal_times_are_refused():
    logs = make_logs(consumer_stamps=10.0 + ENDS / SFREQ + 1e-9)
    with pytest.raises(ValueError, match="not the nominal times"):
        merged(logs)


def test_a_different_command_for_the_same_stamp_is_refused():
    logs = make_logs()
    logs[rt.ACTUATOR][0]["command"] = logs[rt.ACTUATOR][0]["command"][::-1].copy()
    with pytest.raises(ValueError, match="different command"):
        merged(logs)


def test_end_samples_outside_the_stream_are_refused():
    logs = make_logs()
    logs[rt.CONSUMER][0]["end_sample"] = ENDS + N_SAMPLES
    with pytest.raises(ValueError, match="outside"):
        merged(logs)


def test_an_empty_run_merges_to_no_rows():
    logs = make_logs()
    logs[rt.CONSUMER] = ({k: v[:0] for k, v in logs[rt.CONSUMER][0].items()}, logs[rt.CONSUMER][1])
    logs[rt.ACTUATOR] = ({k: v[:0] for k, v in logs[rt.ACTUATOR][0].items()}, logs[rt.ACTUATOR][1])
    raw = merged(logs)
    assert raw.empty and "total_ms" in raw.columns


# --- summary ---------------------------------------------------------------------------------------------------------

def test_percentile_columns_use_numpy_linear_interpolation():
    stats = rt.percentile_columns([1.0, 2.0, 3.0, 4.0, 5.0], [50, 95, 99], "inference")
    assert stats == {"inference_p50_ms": 3.0, "inference_p95_ms": pytest.approx(4.8),
                     "inference_p99_ms": pytest.approx(4.96), "inference_max_ms": 5.0}


def test_percentile_columns_skip_missing_values_and_handle_none():
    assert rt.percentile_columns([np.nan, 2.0, np.nan], [50], "x") == {"x_p50_ms": 2.0, "x_max_ms": 2.0}
    empty = rt.percentile_columns([np.nan], [50], "x")
    assert np.isnan(empty["x_p50_ms"]) and np.isnan(empty["x_max_ms"])
    with pytest.raises(ValueError, match="percentiles"):
        rt.percentile_columns([1.0], [101], "x")


def test_summary_row_counts_percentiles_pacing_and_prefixed_process_info():
    pacing_us = np.linspace(0.0, 100.0, N_SAMPLES)
    logs = make_logs(lost=(1,), pacing_us=pacing_us)
    raw = merged(logs)
    row = rt.summarize_run(raw, logs, CELL, STAGE_DELAYS, PERCENTILES, PACING, exclude={"git_commit", "pkg_numpy"})
    assert {k: row[k] for k in ("subject", "decoder", "window_s", "run")} == {"subject": 3, "decoder": "csp_lda",
                                                                            "window_s": 0.5, "run": 0}
    assert row["n_decisions"] == 4 and row["n_backlog"] == 1 and row["n_commands_lost"] == 1
    assert row["n_commands_unmatched"] == 0 and row["actuator_ended"] is True
    assert row["dropped_samples"] == 1 and row["timed_out"] is True and row["model_sha256"] == "f00d"
    assert row["inference_p50_ms"] == pytest.approx(3.0) and row["inference_max_ms"] == pytest.approx(150.0)
    assert row["inference_p99_ms"] == pytest.approx(np.percentile(INFERENCE_S * 1000, 99))
    for stage in STAGE_DELAYS:
        assert {f"{stage}_p{q}_ms" for q in PERCENTILES} | {f"{stage}_max_ms"} <= set(row)
    assert row["pacing_error_p50_ms"] == pytest.approx(0.05) and row["pacing_error_p99_ms"] == pytest.approx(0.099)
    assert row["pacing_error_max_ms"] == pytest.approx(0.1)
    assert row["consumer_affinity"] == "2" and row["outlet_affinity"] == "6" and row["actuator_affinity"] == "6"
    assert row["outlet_cpu_perf_pinned_pct"] == 99.0 and row["consumer_cpu_model"] == "test cpu"
    assert not any(key.endswith("git_commit") or key.endswith("pkg_numpy") for key in row)  # provenance once


# --- label check -----------------------------------------------------------------------------------------------

def fast_frame(labels, ends=ENDS, cell=CELL):
    return pd.DataFrame({"subject": cell.subject, "decoder": cell.decoder, "window_s": cell.window_s, "run": cell.run,
                         "end_sample": ends, "y_pred": labels})


def test_labels_equal_the_fast_mode():
    raw = merged()
    other = fast_frame(["tongue"] * 4, cell=rt.Cell(4, "csp_lda", 0.5, 0))  # another subject: ignored
    checked, counts = rt.label_check(raw, pd.concat([fast_frame(raw["y_pred"]), other]), CELL)
    assert counts == {"n_ticks_fast": 4, "n_ticks_compared": 4, "n_labels_equal": 4, "labels_equal_fast": True}
    assert checked["label_equal_fast"].all() and (checked["y_fast"] == raw["y_pred"]).all()


def test_one_differing_label_flags_the_run():
    raw = merged()
    labels = list(raw["y_pred"])
    labels[2] = "right_hand"
    checked, counts = rt.label_check(raw, fast_frame(labels), CELL)
    assert counts["n_labels_equal"] == 3 and counts["labels_equal_fast"] is False
    assert list(checked["label_equal_fast"]) == [True, True, False, True]


def test_a_tick_missing_from_either_mode_flags_the_run():
    raw = merged()
    _, counts = rt.label_check(raw, fast_frame(list(raw["y_pred"]) + ["feet"], ends=[*ENDS, 224]), CELL)
    assert counts["n_ticks_fast"] == 5 and counts["labels_equal_fast"] is False
    _, counts = rt.label_check(raw, fast_frame(raw["y_pred"][:3], ends=ENDS[:3]), CELL)
    assert counts["n_ticks_compared"] == 3 and counts["labels_equal_fast"] is False


# --- one cell ------------------------------------------------------------------------------------------------------

def test_cell_name_paths_and_timeout(tmp_path):
    assert CELL.name == "s3_csp_lda_w0.5_run0"
    paths = rt.log_paths(tmp_path, CELL)
    assert list(paths) == list(rt.START_ORDER) and paths[rt.OUTLET].name == "s3_csp_lda_w0.5_run0_outlet.npz"
    assert rt.cell_timeout_s(2500, SFREQ, SETTINGS) == 10.0 + SETTINGS.lead_s + SETTINGS.join_margin_s


def test_cell_jobs_build_consistent_specs(tmp_path):
    data = np.zeros((22, 1000))
    commands = REPLAY_CONFIG["replay"]["commands"]
    paths = rt.log_paths(tmp_path, CELL)
    jobs = rt.cell_jobs(CELL, SETTINGS, data, SFREQ, np.eye(2), commands, STEP, 1000, tmp_path / "m.csv", paths)
    assert [(role, target) for role, target, _ in jobs] == [(rt.ACTUATOR, run_actuator), (rt.CONSUMER, run_consumer),
                                                            (rt.OUTLET, run_outlet)]
    specs = {role: spec for role, _, spec in jobs}
    consumer = specs[rt.CONSUMER]
    assert (consumer.n_samples, consumer.n_channels, consumer.window_samples, consumer.step_samples) == (1000, 22, 125, 25)
    assert (consumer.subject, consumer.decoder, consumer.window_s) == (3, "csp_lda", 0.5)
    assert specs[rt.ACTUATOR].max_commands == 41 and specs[rt.ACTUATOR].commands == tuple(commands.values())
    assert specs[rt.OUTLET].data is data and specs[rt.OUTLET].sfreq == SFREQ
    assert all(specs[role].log_path == paths[role] for role in rt.START_ORDER)


class Exited:
    def __init__(self, exitcode=0):
        self.exitcode = exitcode

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass

    def terminate(self):
        raise AssertionError("an exited process is not terminated")


def writing_runner(logs, codes=None):
    def runner(target, spec, name):
        write_log(spec.log_path, *logs[name])
        return Exited((codes or {}).get(name, 0))
    return runner


def cell_paths_and_jobs(directory):
    paths = rt.log_paths(directory, CELL)
    return paths, [(role, None, SimpleNamespace(log_path=paths[role])) for role in rt.START_ORDER]


def test_replay_cell_reads_the_logs_and_removes_the_temporary_files(tmp_path):
    logs = make_logs()
    directory = tmp_path / "tmp"
    paths, jobs = cell_paths_and_jobs(directory)
    read, wall_s = rt.replay_cell(jobs, paths, 10.0, SETTINGS, writing_runner(logs))
    np.testing.assert_array_equal(read[rt.CONSUMER][0]["t_nominal"], logs[rt.CONSUMER][0]["t_nominal"])
    assert read[rt.ACTUATOR][1]["ended"] is True and wall_s >= 0
    assert not directory.exists()  # emptied, so removed


def test_replay_cell_keeps_a_directory_holding_other_files(tmp_path):
    directory = tmp_path / "tmp"
    directory.mkdir()
    (directory / "other.txt").write_text("x")
    paths, jobs = cell_paths_and_jobs(directory)
    rt.replay_cell(jobs, paths, 10.0, SETTINGS, writing_runner(make_logs()))
    assert [p.name for p in directory.iterdir()] == ["other.txt"]


def test_replay_cell_refuses_stale_logs_and_starts_nothing(tmp_path):
    paths, jobs = cell_paths_and_jobs(tmp_path)
    write_log(paths[rt.OUTLET], {"t": np.zeros(1)}, {})

    def runner(*args):
        raise AssertionError("started despite a stale log")

    with pytest.raises(FileExistsError, match="earlier run"):
        rt.replay_cell(jobs, paths, 10.0, SETTINGS, runner)


def test_a_failed_cell_leaves_its_logs_for_inspection(tmp_path):
    paths, jobs = cell_paths_and_jobs(tmp_path)
    with pytest.raises(rt.ProcessFailure, match="consumer"):
        rt.replay_cell(jobs, paths, 10.0, SETTINGS, writing_runner(make_logs(), codes={rt.CONSUMER: 1}))
    assert all(path.exists() for path in paths.values())
