"""Tests for the real-time and pilot modes of the replay script."""

from copy import deepcopy
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
import pytest

import mi_latency.scripts.run_latency as rl
import mi_latency.scripts.run_replay as rr
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import extract_windows
from mi_latency.decoders import make_decoder
from mi_latency.model_files import file_sha256, load_one_model, save_model
from mi_latency.preprocessing import preprocess_raw
from mi_latency.replay.actuator import receive
from mi_latency.replay.inlet import StreamError, build_replay, consume
from mi_latency.replay.outlet import chunk_starts, nominal_times, stream_samples
from mi_latency.replay.process import RealtimeSettings, write_log
from mi_latency.replay.realtime import ACTUATOR, CONSUMER, OUTLET, Cell, ProcessFailure

REPLAY_CONFIG = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
CLASSICAL_CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
DEEP_CONFIG = load_config(REPO_ROOT / "configs" / "deep_2a.yaml")
SFREQ, N_EEG = 250.0, 6
CLASSES = list(REPLAY_CONFIG["replay"]["commands"])
EVENT_ID = {c: i + 1 for i, c in enumerate(CLASSES)}
CUE_S, END_S = CLASSICAL_CONFIG["dataset"]["cue_s"], CLASSICAL_CONFIG["dataset"]["imagery_end_s"]
PROVENANCE = {"seed": 0, "config": "configs/replay_2a.yaml", "git_commit": "abc", "git_dirty": False}


def make_run(seed: int, n_trials: int = 4) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    codes = [EVENT_ID[CLASSES[i % 4]] for i in range(n_trials)]
    onsets = ((1.0 + 8.0 * np.arange(n_trials)) * SFREQ).astype(int)
    eeg = rng.standard_normal((N_EEG, onsets[-1] + int(8.0 * SFREQ))) * 1e-5
    for onset, code in zip(onsets, codes):
        c = code - 1
        eeg[2 * (c % 3):2 * (c % 3) + 2, onset + int(CUE_S * SFREQ):onset + int(END_S * SFREQ)] *= 1.5 + 0.5 * (c // 3)
    stim = np.zeros(eeg.shape[1])
    stim[onsets] = codes
    info = mne.create_info([f"EEG{i}" for i in range(N_EEG)] + ["STI"], SFREQ, ch_types=["eeg"] * N_EEG + ["stim"])
    return mne.io.RawArray(np.vstack([eeg, stim]), info, verbose=False)


class Exited:
    def __init__(self, codes: dict[str, int], role: str):
        self.codes, self.role = codes, role

    @property
    def exitcode(self):
        return self.codes.get(self.role, 0)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass

    def terminate(self):
        pass


class FakeInlet:
    def __init__(self, items):
        self.items = list(items)

    def pull_sample(self, timeout):
        return self.items.pop(0) if self.items else (None, None)


class FakeCommands:
    def __init__(self):
        self.pushed = []

    def push_sample(self, x, timestamp):
        self.pushed.append(([x[0]], timestamp))


class Clock:
    def __init__(self, start: float):
        self.now = start

    def __call__(self):
        self.now += 1e-6
        return self.now


class Simulator:
    def __init__(self, keep: int | None = None, drop: int | None = None):
        self.keep, self.drop, self.specs, self.cells, self.codes = keep, drop, {}, [], {}

    def __call__(self, target, spec, name):
        self.specs[name] = spec
        if name == OUTLET:
            self.codes[CONSUMER] = self.simulate()
        return Exited(self.codes, name)

    def simulate(self) -> int:
        outlet, consumer, stub = self.specs[OUTLET], self.specs[CONSUMER], self.specs[ACTUATOR]
        s = outlet.settings
        self.cells.append((consumer.subject, consumer.decoder, consumer.window_s))
        samples = stream_samples(outlet.data, s.index_channel)
        t0 = 50.0
        stamps = nominal_times(t0, len(samples), outlet.sfreq)
        t_pushed = stamps + 1e-4
        write_log(outlet.log_path, {"stamp": stamps, "t_pushed": t_pushed,
                                    "deadline": stamps[chunk_starts(len(samples), s.chunk_samples)]},
                  {"t0": t0, "n_samples": len(samples), "chunk_samples": s.chunk_samples, "consumer_left": True,
                   "affinity": "6"})
        items = [(list(row), stamp) for row, stamp in zip(samples, stamps)]
        if self.drop is not None:
            del items[self.drop]
        clock = Clock(start=stamps[-1] + 1.0)
        model, sha = load_one_model(pd.read_csv(consumer.manifest), consumer.subject, consumer.decoder,
                                    consumer.window_s)
        commands = FakeCommands()
        error = None
        try:
            log, received, timed_out = consume(FakeInlet(items[:self.keep]), build_replay(model, consumer, clock),
                                               commands, consumer.n_samples, consumer.n_channels, s.index_channel,
                                               clock, s.lead_s + s.pull_timeout_s, s.pull_timeout_s, s.end_command)
        except StreamError as stream_error:
            log, received, timed_out, error = stream_error.log, stream_error.n_received, False, str(stream_error)
        write_log(consumer.log_path, log.arrays(), {"model_sha256": sha, "n_samples": consumer.n_samples,
                                                    "n_received": received, "timed_out": timed_out,
                                                    "stub_left": True, "error": error, "affinity": "2"})
        arrays, ended = receive(FakeInlet(commands.pushed), clock, s.command_timeout_s, s.end_command, stub.commands,
                                stub.max_commands)
        write_log(stub.log_path, arrays, {"ended": ended, "n_commands": len(arrays["command"]), "affinity": "6"})
        return 0 if error is None else 1


def make_config(tmp_path) -> dict:
    config = deepcopy(REPLAY_CONFIG)
    config["realtime"] |= {"tmp_dir": (tmp_path / "tmp").as_posix(), "require_ac_power": False}
    for key in ("output", "raw_output"):
        config["realtime"][key] = (tmp_path / REPLAY_CONFIG["realtime"][key].removeprefix("results/replay_2a/")).as_posix()
    for key in ("output", "raw_output", "manifest"):
        config["pilot"][key] = (tmp_path / REPLAY_CONFIG["pilot"][key].removeprefix("results/replay_2a/")).as_posix()
    config["pilot"]["model_dir"] = (tmp_path / "models").as_posix()
    return config


# --- one cell ------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def one_model(tmp_path_factory):
    directory = tmp_path_factory.mktemp("models")
    pre = CLASSICAL_CONFIG["preprocessing"]
    filtered = [preprocess_raw(make_run(s), *pre["band_hz"], pre["filter_order"]) for s in (1, 2, 3)]
    trials = extract_windows(filtered, EVENT_ID, CUE_S + CLASSICAL_CONFIG["windows"]["offset_s"], 0.5, (CUE_S, END_S), "none")
    model = make_decoder("csp_lda", CLASSICAL_CONFIG["decoders"]["csp_lda"], seed=0).fit(trials.X, trials.y)
    path = directory / "s1_csp_lda_w0.5.pkl"
    manifest = directory / "manifest.csv"
    pd.DataFrame([{"subject": 1, "decoder": "csp_lda", "window_s": 0.5, "model_file": path.as_posix(),
                   "sha256": save_model(model, path)}]).to_csv(manifest, index=False)
    return model, manifest


CELL = Cell(subject=1, decoder="csp_lda", window_s=0.5, run=0)
TEST_RUN = make_run(seed=10)


def run_cell(config, manifest, reference, runner):
    return rr.realtime_cell(CELL, TEST_RUN, CLASSICAL_CONFIG, config, RealtimeSettings.from_config(config), manifest, reference,
                            PROVENANCE, runner)


def test_one_cell_end_to_end_equals_the_fast_mode(one_model, tmp_path):
    model, manifest = one_model
    config = make_config(tmp_path)
    fast, _ = rr.fast_ticks(model, TEST_RUN, CELL, CLASSICAL_CONFIG, config)
    row, decisions = run_cell(config, manifest, fast, Simulator())
    assert row["n_decisions"] == len(fast) == len(decisions) > 0
    assert row["dropped_samples"] == 0 and row["labels_equal_fast"] is True and row["n_labels_equal"] == len(fast)
    assert row["n_commands_lost"] == 0 and row["actuator_ended"] is True
    assert row["model_sha256"] == file_sha256(rl.resolve_path(pd.read_csv(manifest)["model_file"][0]))
    assert row["git_commit"] == "abc" and (decisions["git_commit"] == "abc").all()
    assert row["consumer_affinity"] == "2" and row["outlet_affinity"] == "6"
    assert {"transport_p99_ms", "inference_p50_ms", "pacing_error_max_ms", "wall_time_s"} <= set(row)
    assert decisions["label_equal_fast"].all() and set(REPLAY_CONFIG["stages"]) <= set(decisions.columns)
    assert not (tmp_path / "tmp").exists()  # temporary logs merged and removed


def test_a_differing_fast_label_flags_the_run_and_keeps_its_rows(one_model, tmp_path):
    model, manifest = one_model
    config = make_config(tmp_path)
    fast, _ = rr.fast_ticks(model, TEST_RUN, CELL, CLASSICAL_CONFIG, config)
    fast.loc[3, "y_pred"] = next(c for c in CLASSES if c != fast.loc[3, "y_pred"])
    row, decisions = run_cell(config, manifest, fast, Simulator())
    assert row["labels_equal_fast"] is False and row["n_labels_equal"] == len(fast) - 1
    assert len(decisions) == len(fast) and not decisions.loc[3, "label_equal_fast"]


def test_a_truncated_stream_is_counted_as_dropped(one_model, tmp_path):
    model, manifest = one_model
    config = make_config(tmp_path)
    fast, _ = rr.fast_ticks(model, TEST_RUN, CELL, CLASSICAL_CONFIG, config)
    row, _ = run_cell(config, manifest, fast, Simulator(keep=TEST_RUN.n_times - 100))
    assert row["dropped_samples"] == 100 and row["timed_out"] is True and row["labels_equal_fast"] is False


def test_a_dropped_sample_fails_the_cell_and_keeps_the_logs(one_model, tmp_path):
    _, manifest = one_model
    config = make_config(tmp_path)
    with pytest.raises(ProcessFailure, match="consumer"):
        run_cell(config, manifest, pd.DataFrame(columns=[*rr.TICK_KEYS, "y_pred"]), Simulator(drop=500))
    assert len(list((tmp_path / "tmp").iterdir())) == 3


def test_fast_ticks_are_the_replay_ticks(one_model):
    model, _ = one_model
    fast, wall_s = rr.fast_ticks(model, TEST_RUN, CELL, CLASSICAL_CONFIG, REPLAY_CONFIG)
    assert list(fast.columns) == [*rr.TICK_KEYS, "y_pred", "command"] and wall_s >= 0
    assert ((fast["end_sample"] + 1) % 25 == 0).all() and fast["end_sample"].min() == 124
    assert (fast["command"] == fast["y_pred"].map(REPLAY_CONFIG["replay"]["commands"])).all()


# --- the night loop --------------------------------------------------------------------------------------------------

@pytest.fixture
def night(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    cells = []
    monkeypatch.setattr(rr, "get_dataset", lambda name, **kw: SimpleNamespace(event_id=EVENT_ID))
    monkeypatch.setattr(rr, "load_runs", lambda dataset, subject, cfg: {
        "0train": [f"T{subject}"], "1test": [f"E{subject}-run{r}" for r in range(6)]})
    monkeypatch.setattr(rr, "fast_reference", lambda path, subjects, runs: pd.DataFrame())

    def cell(cell, raw, data_config, config, settings, manifest, reference, provenance, runner):
        cells.append((cell, raw))
        if cell.subject == 2 and cell.window_s == 1.0:
            raise ProcessFailure("consumer (exit code 1)")
        return {"subject": cell.subject, "decoder": cell.decoder} | dict(provenance), pd.DataFrame(
            {"subject": [cell.subject], "end_sample": [124]})

    monkeypatch.setattr(rr, "realtime_cell", cell)
    return config, cells


def test_a_night_replays_its_subjects_first_run_for_every_decoder_and_window(night):
    config, cells = night
    config["realtime"]["nights"] = {1: [1]}
    rr.run_realtime(config, 0, 1, PROVENANCE)
    latency_config = rr.latency_benchmark_config(config)
    data_config, decoders, _ = rl.source_configs(latency_config)
    expected = [(1, name, float(w), 0) for w in data_config["windows"]["lengths_s"] for name in decoders]
    assert [(c.subject, c.decoder, c.window_s, c.run) for c, _ in cells] == expected
    assert {raw for _, raw in cells} == {"E1-run0"}  # the first session-E run (realtime.runs)
    outputs = rr.realtime_outputs(config, 0, 1)
    assert len(pd.read_csv(outputs["output"])) == len(expected) == 20
    with pytest.raises(FileExistsError):
        rr.run_realtime(config, 0, 1, PROVENANCE)


def test_a_failing_cell_stops_the_night_after_writing_the_cells_before_it(night):
    config, cells = night
    config["realtime"]["nights"] = {1: [1, 2]}
    with pytest.raises(RuntimeError, match=r"s2_\w+_w1_run0: consumer \(exit code 1\)"):
        rr.run_realtime(config, 0, 1, PROVENANCE)
    written = pd.read_csv(rr.realtime_outputs(config, 0, 1)["output"])
    assert len(written) == 20 + 4  # subject 1, then subject 2 up to its first 1 s cell
    assert cells[-1][0].window_s == 1.0


def test_night_guards(night, monkeypatch):
    config, cells = night
    unplanned = max(config["realtime"]["nights"]) + 1
    with pytest.raises(ValueError, match=f"night {unplanned}"):
        rr.run_realtime(config, 0, unplanned, PROVENANCE)
    with pytest.raises(ValueError, match="latency-benchmark seed"):
        rr.run_realtime(config, 1, 1, PROVENANCE)
    config["realtime"]["nights"] = {1: [10]}
    with pytest.raises(ValueError, match="not in the dataset config"):
        rr.run_realtime(config, 0, 1, PROVENANCE)
    config["realtime"]["require_ac_power"] = True
    monkeypatch.setattr(rl, "on_ac_power", lambda: False)
    with pytest.raises(RuntimeError, match="mains power"):
        rr.run_realtime(config, 0, 1, PROVENANCE)
    assert cells == []


# --- the session-T pilot ---------------------------------------------------------------------------------------------

@pytest.fixture
def pilot(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    decoders = {"csp_lda": CLASSICAL_CONFIG["decoders"]["csp_lda"], "eegnet": DEEP_CONFIG["decoders"]["eegnet"] | {"max_epochs": 2, "batch_size": 4}}
    monkeypatch.setattr(rr, "source_configs", lambda cfg: (DEEP_CONFIG, decoders, {"eegnet"}))
    monkeypatch.setattr(rr, "get_dataset", lambda name, **kw: SimpleNamespace(event_id=EVENT_ID))
    monkeypatch.setattr(rr, "load_runs", lambda dataset, subject, cfg: {
        "0train": [make_run(s) for s in (1, 2, 3)], "1test": None})
    return config


def test_pilot_fits_saves_and_replays_each_config_in_both_modes(pilot):
    simulator = Simulator()
    report = rr.run_pilot(pilot, 0, PROVENANCE, runner=simulator)
    outputs = rr.pilot_outputs(pilot, 0)
    assert len(report) == 2 * 2 * 2 and set(report["mode"]) == {"fast", "realtime"}
    realtime = report[report["mode"] == "realtime"]
    assert set(realtime["run"]) == {2}  # the last session-T run (pilot.replayed_runs = 1)
    assert (realtime["dropped_samples"] == 0).all() and realtime["labels_equal_fast"].all()
    fast = report[report["mode"] == "fast"]
    assert list(fast["n_decisions"]) == list(realtime["n_decisions"])
    manifest = pd.read_csv(outputs["manifest"])
    assert len(manifest) == 4 and all(file_sha256(rl.resolve_path(f)) == h
                                      for f, h in zip(manifest["model_file"], manifest["sha256"]))
    assert all(f.startswith(pilot["pilot"]["model_dir"]) for f in manifest["model_file"])
    assert set(simulator.cells) == {(1, n, w) for n in ("csp_lda", "eegnet") for w in (0.5, 3.0)}
    raw = pd.read_csv(outputs["raw_output"])
    assert set(raw["mode"]) == {"fast", "realtime"}
    with pytest.raises(FileExistsError):
        rr.run_pilot(pilot, 0, PROVENANCE, runner=Simulator())


def test_pilot_stops_and_reports_when_samples_are_dropped(pilot):
    with pytest.raises(RuntimeError, match="stop and report"):
        rr.run_pilot(pilot, 0, PROVENANCE, runner=Simulator(keep=1000))
    report = pd.read_csv(rr.pilot_outputs(pilot, 0)["output"])  # written before stopping
    assert (report.loc[report["mode"] == "realtime", "dropped_samples"] > 0).all()


def test_pilot_refuses_test_sessions(pilot):
    pilot["pilot"]["sessions"] = ["1test"]
    with pytest.raises(ValueError, match="test-only"):
        rr.run_pilot(pilot, 0, PROVENANCE, runner=Simulator())


def test_pilot_ok_requires_no_drop_and_equal_labels():
    good = pd.DataFrame({"mode": ["realtime", "fast"], "dropped_samples": [0, np.nan],
                         "labels_equal_fast": [True, np.nan]})
    assert rr.pilot_ok(good)
    assert not rr.pilot_ok(good.assign(dropped_samples=[1, np.nan]))
    assert not rr.pilot_ok(good.assign(labels_equal_fast=[False, np.nan]))
    assert not rr.pilot_ok(good[good["mode"] == "fast"])


# --- pieces and command line -------------------------------------------------------------------------------------------

def test_outputs_and_model_paths(tmp_path):
    config = make_config(tmp_path)
    assert rr.realtime_outputs(REPLAY_CONFIG, 0, 2)["output"].name == "stages_seed0_night2.csv"
    assert set(rr.pilot_outputs(config, 0)) == {"output", "raw_output", "manifest"}
    assert rr.pilot_model_file(REPLAY_CONFIG["pilot"], 1, "eegnet", 3.0, 0) == "models/replay_2a_pilot/s1_eegnet_w3.0_seed0.pkl"
    assert rr.replay_capacity(4.0, 250.0, 125) == 1000 and rr.replay_capacity(1.0, 250.0, 750) == 750


def test_fast_reference_keeps_the_night_subjects_and_runs(tmp_path):
    path = tmp_path / "fast.csv.gz"
    pd.DataFrame({"subject": [1, 1, 2, 3], "decoder": "csp_lda", "window_s": 0.5, "run": [0, 1, 0, 0],
                  "end_sample": 124, "y_pred": "feet", "trial": -1}).to_csv(path, index=False, compression="gzip")
    reference = rr.fast_reference(path, subjects=[1, 2], runs=[0])
    assert list(reference["subject"]) == [1, 2] and list(reference.columns) == [*rr.TICK_KEYS, "y_pred"]


@pytest.mark.parametrize("argv", [["--realtime"], ["--fast", "--night", "1"], ["--pilot", "--night", "1"]])
def test_night_goes_with_realtime_only(argv):
    with pytest.raises(ValueError, match="--night"):
        rr.main(["--config", "configs/replay_2a.yaml", "--seed", "0", *argv])


def test_modes_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        rr.main(["--config", "configs/replay_2a.yaml", "--seed", "0", "--fast", "--pilot"])
