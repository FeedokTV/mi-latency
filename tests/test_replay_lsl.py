"""One real LSL loopback through the outlet, consumer and actuator-stub processes."""

import uuid
from dataclasses import replace

import numpy as np
import pandas as pd
import psutil
import pylsl
import pytest

from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import window_samples
from mi_latency.decoders import make_decide, make_decoder
from mi_latency.model_files import save_model
from mi_latency.preprocessing import design_bandpass
from mi_latency.replay import realtime as rt
from mi_latency.replay.pipeline import DecisionHead, Replay
from mi_latency.replay.process import RealtimeSettings, StreamName

REPLAY_CONFIG = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
CLASSICAL_CONFIG = load_config(REPO_ROOT / "configs" / "classical_2a.yaml")
SFREQ, N_CHANNELS, DURATION_S, WINDOW_S, STEP = 250.0, 22, 2.0, 0.5, 25
CLASSES = list(REPLAY_CONFIG["replay"]["commands"])
RESOLVE_PROBE_S = 3.0  # how long the skip check waits for LSL to find a stream on this machine


def lsl_resolves_locally() -> bool:
    name = f"mi-latency-probe-{uuid.uuid4().hex}"
    outlet = pylsl.StreamOutlet(pylsl.StreamInfo(name, "probe", 1, 0, pylsl.cf_double64, name))
    try:
        return bool(pylsl.resolve_byprop("name", name, minimum=1, timeout=RESOLVE_PROBE_S))
    finally:
        del outlet


def fitted_model():
    rng = np.random.default_rng(0)
    n = window_samples(WINDOW_S, SFREQ)
    X, y = [], []
    for c, label in enumerate(CLASSES):
        scale = np.ones(N_CHANNELS)
        scale[2 * c:2 * c + 2] = 2.0
        X.append(rng.standard_normal((20, N_CHANNELS, n)) * scale[:, None] * 1e-5)
        y += [label] * 20
    return make_decoder("csp_lda", CLASSICAL_CONFIG["decoders"]["csp_lda"], seed=0).fit(np.concatenate(X), np.array(y))


def test_real_lsl_loopback_through_three_processes(tmp_path):
    if not lsl_resolves_locally():
        pytest.skip(f"LSL could not resolve a local stream within {RESOLVE_PROBE_S} s (firewall or network "
                    "settings); the real-time mode cannot run on this machine as configured")
    tag = uuid.uuid4().hex
    allowed = psutil.Process().cpu_affinity()
    settings = replace(RealtimeSettings.from_config(REPLAY_CONFIG),
                       eeg=StreamName(f"mi-latency-test-eeg-{tag}", "EEG", f"eeg-{tag}"),
                       commands=StreamName(f"mi-latency-test-command-{tag}", "Markers", f"command-{tag}"),
                       lead_s=0.5, resolve_timeout_s=20.0, handshake_timeout_s=20.0, command_timeout_s=40.0,
                       join_margin_s=60.0, producer_cpu=allowed[-1], consumer_cpu=allowed[0])
    model = fitted_model()
    model_file = tmp_path / "model.pkl"
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([{"subject": 1, "decoder": "csp_lda", "window_s": WINDOW_S, "model_file": model_file.as_posix(),
                   "sha256": save_model(model, model_file)}]).to_csv(manifest, index=False)
    data = np.random.default_rng(1).standard_normal((N_CHANNELS, int(DURATION_S * SFREQ))) * 1e-5
    pre = CLASSICAL_CONFIG["preprocessing"]
    sos = design_bandpass(*pre["band_hz"], pre["filter_order"], SFREQ)
    cell = rt.Cell(subject=1, decoder="csp_lda", window_s=WINDOW_S, run=0)
    paths = rt.log_paths(tmp_path / "tmp", cell)
    jobs = rt.cell_jobs(cell, settings, data, SFREQ, sos, REPLAY_CONFIG["replay"]["commands"], STEP, 1000, manifest, paths)

    logs, _ = rt.replay_cell(jobs, paths, rt.cell_timeout_s(data.shape[1], SFREQ, settings), settings)
    raw = rt.merge_logs(logs, cell, SFREQ, STEP, REPLAY_CONFIG["stages"], REPLAY_CONFIG["stage_delays"])  # raises unless stamps = nominal

    consumer, outlet, actuator = logs[rt.CONSUMER][1], logs[rt.OUTLET][1], logs[rt.ACTUATOR][1]
    assert consumer["n_received"] == data.shape[1] and not consumer["timed_out"] and consumer["error"] is None
    assert outlet["consumer_left"] and consumer["stub_left"] and actuator["ended"]
    expected_ends = list(range(window_samples(WINDOW_S, SFREQ) - 1, data.shape[1], STEP))
    assert list(raw["end_sample"]) == expected_ends
    assert not raw["command_lost"].any() and actuator["n_commands"] == len(raw)
    assert (raw["t_pushed"] >= raw["t_nominal"]).all()
    assert (raw["t_pulled"] - raw["t_pushed"] > -1e-6).all()  # one clock across processes (± one QPC tick)
    assert (raw[["t_pulled", "t_filtered", "t_window", "t_decide_start", "t_decide_end", "t_command_pushed"]]
            .diff(axis=1).iloc[:, 1:] >= 0).all().all()
    assert consumer["affinity"] == str(allowed[0]) and outlet["affinity"] == str(allowed[-1])
    assert not (tmp_path / "tmp").exists()

    head = DecisionHead("h", make_decide(model), window_samples(WINDOW_S, SFREQ), STEP, REPLAY_CONFIG["replay"]["commands"])
    fast = Replay(sos, N_CHANNELS, 1000, [head])
    fast.start_run()
    labels = [d.label for j in range(data.shape[1]) for d in fast.push(data[:, j:j + 1])]
    assert list(raw["y_pred"]) == labels
