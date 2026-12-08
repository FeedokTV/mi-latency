"""Call-pacing check: config section, conditions, timing with a fake decoder, and the script end to end."""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

import mi_latency.scripts.check_call_pacing as cp
from mi_latency.config import REPO_ROOT, load_config, resolve_path

REPLAY = load_config(REPO_ROOT / "configs" / "replay_2a.yaml")
LATENCY = load_config(resolve_path(REPLAY["models"]["latency_config"]))
DATA = load_config(resolve_path(LATENCY["models"]["deep_config"]))
SETTINGS = REPLAY["call_pacing"] | {"warmup_calls": 2, "timed_calls": 5, "gap_ms": 2}
CONSUMER = {"n_threads": 1, "pinned_cpu": None}
WINDOWS = {0.5: np.zeros((4, 2, 3)), 3.0: np.ones((4, 2, 3))}


def test_config_section():
    settings = REPLAY["call_pacing"]
    assert settings["gap_ms"] == REPLAY["replay"]["step_ms"]
    assert settings["conditions"] == list(cp.CONDITIONS)
    assert set(settings["subjects"]) <= set(DATA["dataset"]["subjects"])
    assert set(settings["windows_s"]) == {min(DATA["windows"]["lengths_s"]), max(DATA["windows"]["lengths_s"])}
    assert 0 < settings["warmup_calls"] < settings["timed_calls"]
    for key in ("output", "raw_output"):
        assert settings[key].startswith("results/replay_2a/") and "{seed}" in settings[key]


def test_pause_for_each_condition():
    assert cp.pause_for("back_to_back", 0.1) is None
    for condition in ("sleep", "spin"):
        assert callable(cp.pause_for(condition, 0.001))
    with pytest.raises(ValueError, match="unknown condition"):
        cp.pause_for("nap", 0.1)
    with pytest.raises(ValueError, match="unknown conditions"):
        cp.check_conditions(["sleep", "nap"])
    with pytest.raises(ValueError, match="twice"):
        cp.check_conditions(["sleep", "sleep"])


class Model:
    def __init__(self, label: int) -> None:
        self.label = label


def fake_decision_function(model, path):
    assert path == cp.DECIDE
    return lambda window: model.label


def test_time_conditions_one_row_per_block_and_condition(monkeypatch):
    monkeypatch.setattr(cp, "decision_function", fake_decision_function)
    models = {("csp_lda", 0.5): Model(0), ("eegnet", 3.0): Model(1)}
    rows, raw = cp.time_conditions(models, WINDOWS, SETTINGS, CONSUMER, [50, 99], np.random.default_rng(0))
    table = pd.DataFrame(rows)
    assert len(table) == 2 * 3 and set(table.condition) == set(cp.CONDITIONS)
    assert set(zip(table.decoder, table.window_s)) == set(models)
    assert (table.n_timed == 5).all() and (table.n_warmup == 2).all() and (table.gap_ms == 2).all()
    assert {"p50_ms", "p99_ms", "torch_threads", "affinity", "cpu_perf_pinned_pct", "wall_time_s"} <= set(table.columns)
    paced = table[table.condition != cp.BACK_TO_BACK]
    assert (paced.wall_time_s >= 7 * 0.002).all()        # 7 paced calls x 2 ms; the pause is outside the timed span
    assert (table.p99_ms < 1.0).all()
    assert len(pd.concat(raw)) == 6 * 5 and set(pd.concat(raw).columns) >= {"condition", "call", "window", "time_ns"}


def test_time_conditions_refuses_unknown_conditions(monkeypatch):
    monkeypatch.setattr(cp, "decision_function", fake_decision_function)
    with pytest.raises(ValueError, match="unknown conditions"):
        cp.time_conditions({("csp_lda", 0.5): Model(0)}, WINDOWS, SETTINGS | {"conditions": ["nap"]}, CONSUMER,
                           [50], np.random.default_rng(0))


def test_main_writes_both_outputs_once(tmp_path, monkeypatch):
    config = copy.deepcopy(REPLAY)
    config["call_pacing"] |= SETTINGS | {"output": str(tmp_path / "pacing.csv"),
                                         "raw_output": str(tmp_path / "pacing_raw.csv.gz")}
    config["realtime"]["require_ac_power"] = False
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    decoders = {"csp_lda": {}, "eegnet": {}}
    monkeypatch.setattr(cp, "source_configs", lambda cfg: (DATA, decoders, {"eegnet"}))
    monkeypatch.setattr(cp, "get_dataset", lambda name, **kw: SimpleNamespace(event_id={}))
    monkeypatch.setattr(cp, "load_runs", lambda dataset, subject, cfg: None)
    monkeypatch.setattr(cp, "session_windows", lambda sessions, event_id, cfg: [
        (w, None, SimpleNamespace(X=WINDOWS.get(w, np.zeros((4, 2, 3))))) for w in DATA["windows"]["lengths_s"]])
    monkeypatch.setattr(cp, "load_subject_models", lambda manifest, subject, names, lengths: (
        {(n, w): Model(0) for n in names for w in lengths}, {(n, w): "hash" for n in names for w in lengths}))
    monkeypatch.setattr(cp, "check_loaded_labels", lambda models, inputs, reported: None)
    monkeypatch.setattr(cp, "reference_labels", lambda cfg, seed: pd.DataFrame({"subject": [1]}))
    monkeypatch.setattr(cp, "decision_function", fake_decision_function)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: pd.DataFrame())
    cp.main(["--config", str(path), "--seed", str(REPLAY["models"]["seed"])])
    monkeypatch.undo()
    table = pd.read_csv(tmp_path / "pacing.csv")
    assert len(table) == 2 * 2 * 3 and set(table.subject) == {1}
    assert {"model_sha256", "git_commit", "seed", "config", "cpu_model"} <= set(table.columns)
    assert len(pd.read_csv(tmp_path / "pacing_raw.csv.gz")) == 12 * 5
    with pytest.raises(FileExistsError):
        cp.main(["--config", str(path), "--seed", str(REPLAY["models"]["seed"])])


def test_main_refuses_the_wrong_seed(tmp_path):
    config = copy.deepcopy(REPLAY)
    config["call_pacing"] |= {"output": str(tmp_path / "p.csv"), "raw_output": str(tmp_path / "p.csv.gz")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="latency-benchmark seed"):
        cp.main(["--config", str(path), "--seed", str(REPLAY["models"]["seed"] + 1)])
