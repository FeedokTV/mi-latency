"""Tests for the latency benchmark script (pilot mode and launches)."""

import time
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psutil
import pytest

import mi_latency.scripts.run_latency as rl
import mi_latency.scripts.run_offline as run_offline
from mi_latency.config import REPO_ROOT, load_config
from mi_latency.data import Trials
from mi_latency.decoders import make_decoder
from mi_latency.model_files import file_sha256

LATENCY_CONFIG = load_config(REPO_ROOT / "configs" / "latency_2a.yaml")
DATA_CONFIG, DECODERS, DEEP_NAMES = rl.source_configs(LATENCY_CONFIG)
N_CHANNELS, SFREQ, N_RUNS, N_PER_CLASS = 22, 250, 6, 12
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]
VOLTS = 1e-5
EVENT_ID = {c: i for i, c in enumerate(CLASSES)}


def synthetic_trials(length_s: float, seed: int = 0) -> Trials:
    rng = np.random.default_rng(seed)
    n_samples = round(length_s * SFREQ)
    X, y = [], []
    for c, label in enumerate(CLASSES):
        scale = np.ones(N_CHANNELS)
        scale[2 * c:2 * c + 2] = 1.5
        X.append(rng.standard_normal((N_PER_CLASS, N_CHANNELS, n_samples)) * scale[:, None] * VOLTS)
        y += [label] * N_PER_CLASS
    order = rng.permutation(len(y))
    run = np.repeat(np.arange(N_RUNS), len(y) // N_RUNS)
    return Trials(X=np.concatenate(X)[order], y=np.array(y)[order], artifact=np.zeros(len(y), dtype=bool), run=run)


# --- paths and models --------------------------------------------------------------------------------------------

def test_source_configs_are_the_reported_models():
    assert set(DECODERS) == set(LATENCY_CONFIG["models"]["decoders"])
    assert DEEP_NAMES == {"eegnet", "shallow"}
    assert DECODERS["eegnet"]["optimizer_params"]["lr"] == 1e-3


def test_wrapper_path_only_for_deep_decoders():
    paths = LATENCY_CONFIG["timing"]["paths"]
    assert rl.applicable_paths("csp_lda", DEEP_NAMES, paths) == ["decide"]
    assert rl.applicable_paths("eegnet", DEEP_NAMES, paths) == ["decide", "wrapper"]
    assert rl.applicable_paths("eegnet", DEEP_NAMES, ["decide"]) == ["decide"]


def test_unknown_path_is_refused():
    with pytest.raises(ValueError, match="unknown timing paths"):
        rl.applicable_paths("csp_lda", DEEP_NAMES, ["decide", "onnx"])
    with pytest.raises(ValueError, match="unknown timing path"):
        rl.decision_function(object(), "onnx")


def test_both_paths_give_the_batch_labels():
    trials = synthetic_trials(0.5)
    models = {"tangent_space": make_decoder("tangent_space", DECODERS["tangent_space"], seed=0).fit(trials.X, trials.y),
              "eegnet": make_decoder("eegnet", DECODERS["eegnet"] | {"max_epochs": 2}, seed=0)
              .fit(trials.X, trials.y, trials.run)}
    for name, model in models.items():
        batch = model.predict(trials.X)
        for path in rl.applicable_paths(name, DEEP_NAMES, LATENCY_CONFIG["timing"]["paths"]):
            decide = rl.decision_function(model, path)
            np.testing.assert_array_equal([decide(x) for x in trials.X], batch)


class Spy:
    def fit(self, X, y, run=None):
        self.X, self.y, self.run = X, y, run
        return self


def test_classical_pilot_model_never_sees_the_timed_run(monkeypatch):
    monkeypatch.setattr(rl, "make_decoder", lambda name, params, seed: Spy())
    trials = synthetic_trials(0.5)
    timed = trials.run == trials.run.max()
    spy = rl.fit_pilot_model("csp_lda", {}, trials.X, trials.y, trials.run, timed, DEEP_NAMES, seed=0)
    assert len(spy.X) == (~timed).sum() and spy.run is None
    assert not any((spy.X == x).all() for x in trials.X[timed])


def test_deep_pilot_model_gets_runs_for_its_validation_split(monkeypatch):
    monkeypatch.setattr(rl, "make_decoder", lambda name, params, seed: Spy())
    trials = synthetic_trials(0.5)
    timed = trials.run == trials.run.max()
    spy = rl.fit_pilot_model("eegnet", {}, trials.X, trials.y, trials.run, timed, DEEP_NAMES, seed=0)
    np.testing.assert_array_equal(spy.run, trials.run)  # the deep model validates on the timed run


# --- timing cell -------------------------------------------------------------------------------------------------

def test_warmup_check_known_values():
    times = np.array([4, 4, 2, 2, 2, 2]) * 1_000_000  # ns: first two 4 ms, rest 2 ms
    check = rl.warmup_check(times, n_first=2)
    assert check == {"warmup_median_first_ms": 4.0, "warmup_median_rest_ms": 2.0, "warmup_rel_diff": 1.0,
                     "warmup_signed_diff": 1.0}


def test_warmup_check_sign_shows_which_side_was_slower():
    faster_first = np.array([1, 1, 2, 2, 2, 2]) * 1_000_000
    check = rl.warmup_check(faster_first, n_first=2)
    assert check["warmup_signed_diff"] == -0.5 and check["warmup_rel_diff"] == 0.5


@pytest.mark.parametrize("n_first", [0, 6, 7, -1])
def test_warmup_check_needs_calls_on_both_sides(n_first):
    with pytest.raises(ValueError):
        rl.warmup_check(np.ones(6), n_first)


def test_warmup_check_rejects_zero_median():
    with pytest.raises(ValueError, match="not positive"):
        rl.warmup_check(np.array([1, 0, 0, 0]), n_first=1)


def test_timed_window_indices_continue_after_warmup():
    order = np.array([3, 1, 2])
    np.testing.assert_array_equal(rl.timed_window_indices(order, n_warmup=2, n_timed=5), [2, 3, 1, 2, 3])
    np.testing.assert_array_equal(rl.timed_window_indices(order, n_warmup=0, n_timed=2), [3, 1])


def test_time_cell_applies_the_thread_setting_and_records_it():
    cpu = psutil.Process().cpu_affinity()[0]
    timing = {"warmup_calls": 3, "timed_calls": 20, "percentiles": [50, 99]}
    seen = []

    def decide(window):  # takes ~20 µs, well above the timer's resolution, so no duration reads 0
        seen.append(window)
        end = time.perf_counter_ns() + 20_000
        while time.perf_counter_ns() < end:
            pass

    row, times = rl.time_cell(decide, np.arange(4.0)[:, None], np.array([2, 0, 1, 3]),
                              {"n_threads": 1, "pinned_cpu": cpu}, timing, n_first=5)
    assert times.shape == (20,) and len(seen) == 23
    assert row["n_warmup"] == 3 and row["n_timed"] == 20
    assert row["torch_threads"] == 1 and row["affinity"] == str(cpu)
    assert {"p50_ms", "p99_ms", "min_ms", "mean_ms", "max_ms", "warmup_rel_diff", "cpu_freq_current_mhz",
            "timer_resolution_ns", "cpu_perf_total_pct", "cpu_perf_pinned_pct", "cpu_nominal_mhz"} <= set(row)


def test_ac_power_required_only_when_configured(monkeypatch):
    for state in (False, None):
        monkeypatch.setattr(rl, "on_ac_power", lambda state=state: state)
        with pytest.raises(RuntimeError, match="mains power"):
            rl.check_ac_power({"require_ac_power": True})
        rl.check_ac_power({"require_ac_power": False})
    monkeypatch.setattr(rl, "on_ac_power", lambda: True)
    rl.check_ac_power({"require_ac_power": True})


# --- outputs -----------------------------------------------------------------------------------------------------

def test_pilot_outputs_carry_counts_and_repeat():
    outputs = rl.pilot_outputs(LATENCY_CONFIG["pilot"], LATENCY_CONFIG["timing"], repeat=2)
    assert outputs["output"].name == "latency_w400_t8000_repeat2.csv"
    assert outputs["raw_output"].name == "latency_raw_w400_t8000_repeat2.csv.gz"
    assert {path.name for path in rl.pilot_outputs(LATENCY_CONFIG["pilot"], LATENCY_CONFIG["timing"]).values()} == {
        "report_w400_t8000.csv", "decision_w400_t8000.csv"}


def test_existing_results_are_never_overwritten(tmp_path):
    rl.refuse_existing([tmp_path / "new.csv"])
    (tmp_path / "old.csv").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        rl.refuse_existing([tmp_path / "new.csv", tmp_path / "old.csv"])


# --- pilot rules ---------------------------------------------------------------------------------------------

def test_main_run_cells_for_the_reported_grid():
    # 9 subjects x 5 windows x 2 thread settings x (2 classical x decide + 2 deep x {decide, wrapper})
    assert rl.main_run_cells(DATA_CONFIG, DECODERS, DEEP_NAMES, LATENCY_CONFIG["timing"]) == 9 * 5 * 2 * 6


def test_estimated_hours():
    assert rl.estimated_hours(n_cells=360, calls_per_cell=1000, ms_per_call=10.0) == pytest.approx(1.0)


def test_p99_spread_is_the_strictest_pair():
    assert rl.p99_spread([2.0, 2.1, 2.2]) == pytest.approx(0.1)


@pytest.mark.parametrize("values", [[2.0], [], [0.0, 1.0]])
def test_p99_spread_invalid(values):
    with pytest.raises(ValueError):
        rl.p99_spread(values)


PILOT = {"repeats": 3, "warmup_tolerance": 0.05, "p99_repeat_tolerance": 0.10, "max_main_run_hours": 4.0,
         "warmup_check_gates": True}  # warm-up check gating; the reporting-only variant is tested below
TIMING = {"warmup_calls": 100, "timed_calls": 1000, "percentiles": [50, 95, 99]}


def pilot_rows(warmup_rel=(0.01, 0.01, 0.01), p99=(2.0, 2.05, 2.1), mean_ms=1.0) -> pd.DataFrame:
    rows = []
    for cell, decoder in enumerate(["csp_lda", "eegnet"]):
        for repeat in (1, 2, 3):
            i = repeat - 1
            rows.append({"subject": 1, "decoder": decoder, "window_s": 0.5, "thread_setting": "single",
                         "path": "decide", "repeat": repeat, "mean_ms": mean_ms,
                         "warmup_rel_diff": warmup_rel[i] if cell == 0 else 0.0,
                         "warmup_signed_diff": -warmup_rel[i] if cell == 0 else 0.0,
                         "p99_ms": p99[i] if cell == 0 else 3.0})
    return pd.DataFrame(rows)


def test_pilot_rules_keep_counts_when_both_checks_hold():
    report, decision = rl.pilot_report(pilot_rows(), PILOT, TIMING, n_main_cells=540)
    assert len(report) == 2 and report["warmup_ok"].all() and report["p_top_ok"].all()
    assert decision["action"].startswith("keep the counts and freeze")
    assert (decision["next_warmup_calls"], decision["next_timed_calls"]) == (100, 1000)
    assert decision["main_hours_est"] == pytest.approx(540 * 1100 * 1.0 / 3.6e6)


def test_pilot_rules_double_warmup_first():
    # both checks fail; the warm-up is fixed first
    _, decision = rl.pilot_report(pilot_rows(warmup_rel=(0.01, 0.06, 0.01), p99=(2.0, 3.0, 2.0)), PILOT, TIMING, 540)
    assert not decision["warmup_ok"] and not decision["p_top_ok"]
    assert (decision["next_warmup_calls"], decision["next_timed_calls"]) == (200, 1000)


def test_pilot_rules_double_timed_calls_within_the_time_limit():
    _, decision = rl.pilot_report(pilot_rows(p99=(2.0, 2.0, 2.3)), PILOT, TIMING, 540)  # spread 0.15
    assert decision["warmup_ok"] and not decision["p_top_ok"]
    assert (decision["next_warmup_calls"], decision["next_timed_calls"]) == (100, 2000)


def test_pilot_rules_stop_doubling_at_the_time_limit():
    # 540 cells x 2100 calls x 20 ms = 6.3 h > 4 h
    _, decision = rl.pilot_report(pilot_rows(p99=(2.0, 2.0, 2.3), mean_ms=20.0), PILOT, TIMING, 540)
    assert decision["action"].startswith("keep the counts: doubling would exceed")
    assert decision["next_timed_calls"] == 1000


WARMUP_REPORTED_ONLY = PILOT | {"warmup_check_gates": False}  # warm-up check reported, not gating


def test_amended_rule_reports_but_does_not_double_the_warmup():
    report, decision = rl.pilot_report(pilot_rows(warmup_rel=(0.01, 0.06, 0.01)), WARMUP_REPORTED_ONLY, TIMING, 540)
    assert not decision["warmup_ok"] and decision["p_top_ok"] and not decision["warmup_check_gates"]
    assert decision["action"].startswith("keep the counts and freeze")
    assert (decision["next_warmup_calls"], decision["next_timed_calls"]) == (100, 1000)
    assert report.loc[0, "warmup_signed_min"] == -0.06 and not report.loc[0, "warmup_ok"]


def test_amended_rule_still_applies_the_p99_rule_when_the_warmup_check_fails():
    _, decision = rl.pilot_report(pilot_rows(warmup_rel=(0.01, 0.06, 0.01), p99=(2.0, 3.0, 2.0)), WARMUP_REPORTED_ONLY, TIMING, 540)
    assert (decision["next_warmup_calls"], decision["next_timed_calls"]) == (100, 2000)
    _, limited = rl.pilot_report(pilot_rows(warmup_rel=(0.06,) * 3, p99=(2.0, 3.0, 2.0), mean_ms=20.0), WARMUP_REPORTED_ONLY,
                                 TIMING, 540)
    assert (limited["next_warmup_calls"], limited["next_timed_calls"]) == (100, 1000)


def test_tolerances_are_inclusive():
    # binary-exact values, so the spread equals the tolerance exactly ((2.25 - 2) / 2 = 0.125)
    pilot = PILOT | {"warmup_tolerance": 0.0625, "p99_repeat_tolerance": 0.125}
    report, _ = rl.pilot_report(pilot_rows(warmup_rel=(0.0625,) * 3, p99=(2.0, 2.25, 2.0)), pilot, TIMING, 540)
    assert report["warmup_ok"].all() and report["p_top_ok"].all()


def test_pilot_report_needs_every_repeat_of_every_cell():
    rows = pilot_rows()
    with pytest.raises(ValueError, match="repeats"):
        rl.pilot_report(rows[rows["repeat"] < 3], PILOT, TIMING, 540)
    with pytest.raises(ValueError, match="missing"):
        rl.pilot_report(rows.drop(index=0), PILOT, TIMING, 540)


# --- one pilot process and the launcher, end to end on synthetic data --------------------------------------------

@pytest.fixture
def small_pilot(tmp_path, monkeypatch):
    config = deepcopy(LATENCY_CONFIG)
    cpu = psutil.Process().cpu_affinity()[0]
    config["timing"] |= {"warmup_calls": 2, "timed_calls": 12, "require_ac_power": False,
                         "thread_settings": {"single": {"n_threads": 1, "pinned_cpu": cpu},
                                             "multi": {"n_threads": 2, "pinned_cpu": None}}}
    config["pilot"] |= {"warmup_check_calls": 4}
    for key in ("output", "raw_output", "report_output", "decision_output"):
        config["pilot"][key] = str(tmp_path / LATENCY_CONFIG["pilot"][key].removeprefix("results/latency_2a/"))
    decoders = {name: params | ({"max_epochs": 2} if name in DEEP_NAMES else {}) for name, params in DECODERS.items()}
    monkeypatch.setattr(rl, "source_configs", lambda cfg: (DATA_CONFIG, decoders, DEEP_NAMES))
    monkeypatch.setattr(rl, "get_dataset", lambda name, **kw: SimpleNamespace(event_id=EVENT_ID))
    loaded = []

    def load_runs(dataset, subject, cfg):
        loaded.append(subject)
        return {"0train": [f"run{i}" for i in range(N_RUNS)], "1test": None}

    monkeypatch.setattr(rl, "load_runs", load_runs)
    monkeypatch.setattr(rl, "preprocess_raw", lambda raw, *args: raw)
    monkeypatch.setattr(rl, "extract_windows", lambda runs, event_id, start, length_s, *args: synthetic_trials(length_s))
    return config, loaded


PROVENANCE = {"seed": 0, "config": "configs/latency_2a.yaml", "git_commit": "abc", "git_dirty": False}


def test_fit_pilot_models_hold_out_the_last_run_and_check_the_deep_validation_run(small_pilot):
    # shared with the replay pilot: the held-out run is never trained on by a classical model and is the
    # deep model's validation run
    _, decoders, _ = rl.source_configs(None)
    runs = [f"run{i}" for i in range(N_RUNS)]
    models, held_out = rl.fit_pilot_models(runs, EVENT_ID, DATA_CONFIG, decoders, DEEP_NAMES, ["csp_lda"], [0.5], 1, 0)
    assert set(models) == {("csp_lda", 0.5)} and len(held_out[0.5]) == N_PER_CLASS * len(CLASSES) // N_RUNS
    assert decoders["eegnet"]["validation_runs"] != 2
    with pytest.raises(ValueError, match="validation run"):
        rl.fit_pilot_models(runs, EVENT_ID, DATA_CONFIG, decoders, DEEP_NAMES, ["eegnet"], [0.5], 2, 0)


def test_one_pilot_process_end_to_end(small_pilot):
    config, loaded = small_pilot
    rl.run_pilot_repeat(config, seed=0, repeat=1, provenance=PROVENANCE)
    outputs = rl.pilot_outputs(config["pilot"], config["timing"], repeat=1)
    rows = pd.read_csv(outputs["output"])
    raw = pd.read_csv(outputs["raw_output"])
    # 2 windows x 2 thread settings x (csp_lda: decide; eegnet: decide + wrapper)
    assert len(rows) == 2 * 2 * 3 and loaded == config["pilot"]["subjects"]
    assert set(rows["decoder"]) == set(config["pilot"]["decoders"])
    assert set(rows.loc[rows["decoder"] == "csp_lda", "path"]) == {"decide"}
    assert (rows["n_timed"] == 12).all() and (rows["n_windows"] == N_PER_CLASS * 4 // N_RUNS).all()
    assert (rows["repeat"] == 1).all() and (rows["git_commit"] == "abc").all()
    assert set(rows.loc[rows["thread_setting"] == "single", "torch_threads"]) == {1}
    assert len(raw) == len(rows) * 12 and raw["window"].between(0, 7).all()
    assert sorted(rows["block"].unique()) == [0, 1, 2, 3]  # every (decoder, window) block once
    with pytest.raises(FileExistsError):
        rl.run_pilot_repeat(config, seed=0, repeat=1, provenance=PROVENANCE)


def test_block_order_follows_the_seed(small_pilot):
    config, _ = small_pilot
    blocks = []
    for repeat, seed in ((1, 0), (2, 0), (3, 1)):
        rl.run_pilot_repeat(config, seed=seed, repeat=repeat, provenance=PROVENANCE)
        rows = pd.read_csv(rl.pilot_outputs(config["pilot"], config["timing"], repeat)["output"])
        blocks.append(rows.drop_duplicates("block").sort_values("block")[["decoder", "window_s"]].values.tolist())
        raw = pd.read_csv(rl.pilot_outputs(config["pilot"], config["timing"], repeat)["raw_output"])
        blocks[-1].append(raw["window"].tolist())
    assert blocks[0] == blocks[1]  # same seed: same block and call order in every repeat
    assert blocks[0] != blocks[2]


def test_pilot_refuses_test_sessions(small_pilot):
    config, _ = small_pilot
    config["pilot"]["sessions"] = ["0train", "1test"]
    with pytest.raises(ValueError, match="test-only"):
        rl.run_pilot_repeat(config, seed=0, repeat=1, provenance=PROVENANCE)


def test_launcher_runs_each_repeat_in_its_own_call_and_writes_the_decision(small_pilot):
    config, _ = small_pilot
    launched = []

    def launch(argv):
        launched.append(argv)
        assert argv[1:3] == ["-m", "mi_latency.scripts.run_latency"] and "--pilot-repeat" in argv
        rl.run_pilot_repeat(config, seed=int(argv[argv.index("--seed") + 1]),
                            repeat=int(argv[argv.index("--pilot-repeat") + 1]), provenance=PROVENANCE)

    decision = rl.run_pilot(config, seed=0, config_arg="configs/latency_2a.yaml", provenance=PROVENANCE, launch=launch)
    assert [int(argv[-1]) for argv in launched] == [1, 2, 3]
    outputs = rl.pilot_outputs(config["pilot"], config["timing"])
    report = pd.read_csv(outputs["report_output"])
    assert len(report) == 12 and (report["n_repeats"] == 3).all()
    assert pd.read_csv(outputs["decision_output"]).loc[0, "action"] == decision["action"]
    assert decision["main_cells"] == 540


def test_launcher_checks_power_and_existing_files_before_launching(small_pilot, monkeypatch):
    config, _ = small_pilot
    launched = []
    config["timing"]["require_ac_power"] = True
    monkeypatch.setattr(rl, "on_ac_power", lambda: False)
    with pytest.raises(RuntimeError):
        rl.run_pilot(config, 0, "c.yaml", PROVENANCE, launch=launched.append)
    config["timing"]["require_ac_power"] = False
    report = rl.pilot_outputs(config["pilot"], config["timing"])["report_output"]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("earlier", encoding="utf-8")
    with pytest.raises(FileExistsError):
        rl.run_pilot(config, 0, "c.yaml", PROVENANCE, launch=launched.append)
    assert launched == []


# --- command line ------------------------------------------------------------------------------------------------

CONFIG_ARGS = ["--config", str(REPO_ROOT / "configs" / "latency_2a.yaml"), "--seed", "0"]


@pytest.mark.parametrize("repeat", ["0", "4"])
def test_pilot_repeat_outside_the_configured_repeats(repeat):
    with pytest.raises(ValueError, match="pilot-repeat"):
        rl.main([*CONFIG_ARGS, "--pilot-repeat", repeat])


def test_a_mode_is_required():
    with pytest.raises(SystemExit):
        rl.main(CONFIG_ARGS)
    with pytest.raises(SystemExit):
        rl.main([*CONFIG_ARGS, "--fit", "--launch", "1"])  # one mode at a time


def test_main_run_refuses_other_seeds_before_anything_else():
    with pytest.raises(ValueError, match="not in the main run's seeds"):
        rl.main(["--config", CONFIG_ARGS[1], "--seed", "1", "--fit"])
    with pytest.raises(ValueError, match="not in the main run's seeds"):
        rl.main(["--config", CONFIG_ARGS[1], "--seed", "1", "--launch", "1"])


@pytest.mark.parametrize("launch", ["0", "3"])
def test_launch_outside_the_configured_launches(launch):
    with pytest.raises(ValueError, match="--launch"):
        rl.main([*CONFIG_ARGS, "--launch", launch])


# --- main run: names, reference rows, label check ----------------------------------------------------------------

def test_main_outputs_per_stage_and_launch():
    stage1 = rl.main_outputs(LATENCY_CONFIG["main"], seed=0)
    assert set(stage1) == {"manifest", "refit_check"}
    launches = [rl.main_outputs(LATENCY_CONFIG["main"], seed=0, launch=n) for n in (1, 2)]
    assert set(launches[0]) == {"output", "raw_output"}
    assert launches[0]["output"] != launches[1]["output"] and "launch2" in launches[1]["raw_output"].name


def test_model_file_names_every_key():
    path = rl.model_file(LATENCY_CONFIG, 3, "eegnet", 0.5, 0)
    assert path.startswith(LATENCY_CONFIG["models"]["output_dir"] + "/") and "\\" not in path
    assert all(part in path for part in ("3", "eegnet", "0.5", "seed0"))
    assert path != rl.model_file(LATENCY_CONFIG, 3, "eegnet", 1.0, 0)


def test_reference_labels_are_the_reported_rows():
    reference = rl.reference_labels(LATENCY_CONFIG, seed=0)
    # 9 subjects x 5 windows x 4 decoders x 288 session-E trials
    assert len(reference) == 9 * 5 * 4 * 288
    assert set(reference["decoder"]) == set(LATENCY_CONFIG["models"]["decoders"])
    assert not reference.duplicated(list(rl.LABEL_KEYS)).any()


def test_reference_labels_refuse_rows_of_another_seed():
    with pytest.raises(ValueError, match="another seed"):
        rl.reference_labels(LATENCY_CONFIG, seed=1)  # the classical rows are seed 0


def labels(y_pred, y_true=None, y_decide=None, trials=None) -> pd.DataFrame:
    trials = range(len(y_pred)) if trials is None else trials
    frame = pd.DataFrame({"subject": 1, "decoder": "csp_lda", "window_s": 0.5, "trial": list(trials),
                          "y_true": y_true or y_pred, "y_pred": y_pred})
    return frame.assign(y_decide=y_decide or y_pred)


def test_label_check_passes_on_identical_labels():
    check = rl.label_check(labels(["a", "b", "c"]), labels(["a", "b", "c"]).drop(columns="y_decide"))
    assert check.loc[0, ["n_refit", "n_reported", "n_equal", "n_decide_equal"]].tolist() == [3, 3, 3, 3]
    assert check["all_equal"].all()


@pytest.mark.parametrize("refit", [
    labels(["a", "b", "x"]),                           # a predicted label differs
    labels(["a", "b", "c"], y_true=["a", "b", "x"]),   # not the same trials
    labels(["a", "b", "c"], y_decide=["a", "b", "x"]),  # decide() differs from predict()
    labels(["a", "b"]),                                # a reported trial is missing
    labels(["a", "b", "c", "d"]),                      # an extra trial
    labels(["a", "b", "c"], trials=[0, 1, 5]),         # a trial index differs
])
def test_label_check_fails_on_any_difference(refit):
    check = rl.label_check(refit, labels(["a", "b", "c"]).drop(columns="y_decide"))
    assert not check["all_equal"].any()


def test_label_check_refuses_duplicate_trials():
    with pytest.raises(pd.errors.MergeError):
        rl.label_check(labels(["a", "a"], trials=[0, 0]), labels(["a"]).drop(columns="y_decide"))


# --- main run end to end on synthetic data -----------------------------------------------------------------------

@pytest.fixture
def small_main(tmp_path, monkeypatch):
    config = deepcopy(LATENCY_CONFIG)
    cpu = psutil.Process().cpu_affinity()[0]
    config["timing"] |= {"warmup_calls": 2, "timed_calls": 12, "require_ac_power": False,
                         "thread_settings": {"single": {"n_threads": 1, "pinned_cpu": cpu},
                                             "multi": {"n_threads": 2, "pinned_cpu": None}}}
    config["pilot"] |= {"warmup_check_calls": 4}
    config["models"]["output_dir"] = (tmp_path / "models").as_posix()
    for key in ("manifest", "refit_check", "output", "raw_output"):
        config["main"][key] = str(tmp_path / LATENCY_CONFIG["main"][key].removeprefix("results/latency_2a/"))
    data_config = deepcopy(DATA_CONFIG)
    data_config["dataset"]["subjects"] = [1, 2]
    data_config["windows"]["lengths_s"] = [0.5, data_config["windows"]["standard_s"]]
    decoders = {name: params | ({"max_epochs": 2} if name in DEEP_NAMES else {}) for name, params in DECODERS.items()}
    monkeypatch.setattr(rl, "source_configs", lambda cfg: (data_config, decoders, DEEP_NAMES))
    monkeypatch.setattr(rl, "get_dataset", lambda name, **kw: SimpleNamespace(event_id=EVENT_ID))
    monkeypatch.setattr(rl, "load_runs", lambda dataset, subject, cfg: {
        "0train": [("train", subject)], "1test": [("test", subject)]})
    monkeypatch.setattr(run_offline, "preprocess_raw", lambda raw, *args: raw)
    monkeypatch.setattr(run_offline, "extract_windows", lambda runs, event_id, start, length_s, *args: synthetic_trials(
        length_s, seed=10 * runs[0][1] + (runs[0][0] == "test")))

    reference = []
    for subject in data_config["dataset"]["subjects"]:
        _, predictions = rl.fit_subject(rl.load_runs(None, subject, None), EVENT_ID, data_config, decoders, seed=0)
        reference.append(predictions.assign(subject=subject))
    reference = pd.concat(reference, ignore_index=True)[[*rl.LABEL_KEYS, "y_true", "y_pred"]]
    monkeypatch.setattr(rl, "reference_labels", lambda cfg, seed: reference.copy())
    return config, data_config, decoders, reference


def test_fit_subject_keeps_every_model_and_its_decide_labels(small_main):
    _, data_config, decoders, _ = small_main
    fitted, predictions = rl.fit_subject(rl.load_runs(None, 1, None), EVENT_ID, data_config, decoders, seed=0)
    assert set(fitted) == {(name, w) for name in decoders for w in data_config["windows"]["lengths_s"]}
    assert len(predictions) == len(fitted) * N_PER_CLASS * len(CLASSES)
    assert (predictions["y_decide"] == predictions["y_pred"]).all()


def test_fit_saves_models_only_after_every_check(small_main):
    config, _, decoders, _ = small_main
    rl.run_fit(config, seed=0, provenance=PROVENANCE)
    outputs = rl.main_outputs(config["main"], 0)
    manifest, check = pd.read_csv(outputs["manifest"]), pd.read_csv(outputs["refit_check"])
    assert len(manifest) == len(check) == 2 * 2 * len(decoders) and check["all_equal"].all()
    assert all(file_sha256(rl.resolve_path(f)) == sha for f, sha in zip(manifest["model_file"], manifest["sha256"]))
    assert (manifest["git_commit"] == "abc").all()
    with pytest.raises(FileExistsError):  # never overwrites models or tables
        rl.run_fit(config, seed=0, provenance=PROVENANCE)


def test_fit_stops_on_a_label_difference_and_saves_nothing(small_main, monkeypatch):
    config, _, _, reference = small_main
    changed = reference.copy()
    last = changed.index[(changed["subject"] == 2)][-1]
    changed.loc[last, "y_pred"] = "not a class"
    monkeypatch.setattr(rl, "reference_labels", lambda cfg, seed: changed)
    with pytest.raises(RuntimeError, match="subject 2: refit labels differ"):
        rl.run_fit(config, seed=0, provenance=PROVENANCE)
    outputs = rl.main_outputs(config["main"], 0)
    assert not outputs["manifest"].exists() and not rl.resolve_path(config["models"]["output_dir"]).exists()
    check = pd.read_csv(outputs["refit_check"])  # the check table is written, showing where
    assert check["all_equal"].sum() == len(check) - 1


def test_launch_times_every_cell_with_the_model_hashes(small_main):
    config, data_config, decoders, _ = small_main
    rl.run_fit(config, seed=0, provenance=PROVENANCE)
    rl.run_launch(config, seed=0, launch=1, provenance=PROVENANCE)
    outputs = rl.main_outputs(config["main"], 0, launch=1)
    rows, raw = pd.read_csv(outputs["output"]), pd.read_csv(outputs["raw_output"])
    assert len(rows) == rl.main_run_cells(data_config, decoders, DEEP_NAMES, config["timing"]) == 2 * 2 * 2 * 6
    assert (rows["launch"] == 1).all() and (rows["n_timed"] == 12).all()
    manifest = pd.read_csv(rl.main_outputs(config["main"], 0)["manifest"])
    merged = rows.merge(manifest[list(rl.MODEL_KEYS) + ["sha256"]], on=list(rl.MODEL_KEYS))
    assert len(merged) == len(rows) and (merged["model_sha256"] == merged["sha256"]).all()
    assert len(raw) == len(rows) * 12 and set(raw["launch"]) == {1}
    with pytest.raises(FileExistsError):
        rl.run_launch(config, seed=0, launch=1, provenance=PROVENANCE)


def test_two_launches_time_in_the_same_order(small_main):
    config, *_ = small_main
    rl.run_fit(config, seed=0, provenance=PROVENANCE)
    orders = []
    for launch in (1, 2):
        rl.run_launch(config, seed=0, launch=launch, provenance=PROVENANCE)
        raw = pd.read_csv(rl.main_outputs(config["main"], 0, launch)["raw_output"])
        orders.append(raw[["subject", "decoder", "window_s", "thread_setting", "path", "window"]].values.tolist())
    assert orders[0] == orders[1]


def test_launch_refuses_a_changed_model_file(small_main):
    config, *_ = small_main
    rl.run_fit(config, seed=0, provenance=PROVENANCE)
    manifest = pd.read_csv(rl.main_outputs(config["main"], 0)["manifest"])
    path = rl.resolve_path(manifest["model_file"].iloc[-1])
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="differs from the manifest"):
        rl.run_launch(config, seed=0, launch=1, provenance=PROVENANCE)
    assert not rl.main_outputs(config["main"], 0, launch=1)["output"].exists()


def test_launch_refuses_models_whose_labels_differ_from_the_reported(small_main, monkeypatch):
    config, _, _, reference = small_main
    rl.run_fit(config, seed=0, provenance=PROVENANCE)
    changed = reference.copy()
    changed.loc[changed.index[0], "y_pred"] = "not a class"
    monkeypatch.setattr(rl, "reference_labels", lambda cfg, seed: changed)
    with pytest.raises(RuntimeError, match="decide\\(\\) labels differ"):
        rl.run_launch(config, seed=0, launch=1, provenance=PROVENANCE)


def test_launch_checks_power_before_loading(small_main, monkeypatch):
    config, *_ = small_main
    config["timing"]["require_ac_power"] = True
    monkeypatch.setattr(rl, "on_ac_power", lambda: None)
    with pytest.raises(RuntimeError, match="mains power"):
        rl.run_launch(config, seed=0, launch=1, provenance=PROVENANCE)  # no manifest yet: power is checked first


def test_launch_needs_every_model_in_the_manifest(small_main):
    config, *_ = small_main
    rl.run_fit(config, seed=0, provenance=PROVENANCE)
    path = rl.main_outputs(config["main"], 0)["manifest"]
    manifest = pd.read_csv(path)
    manifest.iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="manifest has 0 entries"):
        rl.run_launch(config, seed=0, launch=1, provenance=PROVENANCE)
