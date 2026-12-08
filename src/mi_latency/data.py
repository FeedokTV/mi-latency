"""MOABB loading, the train/test session split and window extraction.

Runs stay continuous so the causal filter runs over the whole recording before epoching.
Test sessions: never used for fitting, scaling, filter or window choices, hyperparameters or early stopping.
"""

import os
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne
import moabb.datasets
import numpy as np
from moabb.datasets.base import BaseDataset
from scipy.io import loadmat

from mi_latency.config import resolve_path

Sessions = dict[str, list[mne.io.BaseRaw]]

MICROVOLT = 1e-6  # BNCI .mat files store microvolts

_MNE_DATA_ENV = "MNE_DATA"

# MOABB's annotation for expert-marked trials (2a); also used for marks read from the .mat files (2b).
ARTIFACT_LABEL = "bnci_artifact"


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    subjects: list[int]
    train_sessions: list[str]
    test_sessions: list[str]
    data_dir: Path
    cue_s: float  # cue onset after the MOABB event (trial start), desc_2a.pdf
    imagery_end_s: float  # end of the imagery period after the event
    # Sessions delivered as one raw (2b): session -> trials per run, cut by `split_runs`; unlisted stay one run.
    trials_per_run: dict[str, int] | None = None
    # Artifact marks MOABB does not expose (2b): session -> (.mat file name with {subject}, struct index).
    mat_artifacts: dict[str, tuple[str, int]] | None = None

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> "DatasetConfig":
        config = cls(
            name=cfg["name"],
            subjects=list(cfg["subjects"]),
            train_sessions=list(cfg["train_sessions"]),
            test_sessions=list(cfg["test_sessions"]),
            data_dir=resolve_path(cfg["data_dir"]),
            cue_s=float(cfg["cue_s"]),
            imagery_end_s=float(cfg["imagery_end_s"]),
            trials_per_run=({s: int(n) for s, n in cfg["trials_per_run"].items()}
                            if cfg.get("trials_per_run") else None),
            mat_artifacts=({s: (str(file), int(index)) for s, (file, index) in cfg["mat_artifacts"].items()}
                           if cfg.get("mat_artifacts") else None),
        )
        sessions = set(config.train_sessions) | set(config.test_sessions)
        if config.mat_artifacts is not None and set(config.mat_artifacts) != sessions:
            raise ValueError(f"mat_artifacts must name every session once: {sorted(config.mat_artifacts)} vs "
                             f"{sorted(sessions)}")
        if config.trials_per_run is not None:
            if unknown := set(config.trials_per_run) - sessions:
                raise ValueError(f"trials_per_run names sessions not in the config: {sorted(unknown)}")
            if min(config.trials_per_run.values()) < 1:
                raise ValueError(f"trials_per_run must be positive: {config.trials_per_run}")
        return config

    @property
    def dataset_options(self) -> dict[str, Any]:
        """MOABB constructor options that expose the expert artifact marks (none if they come from .mat files)."""
        return {} if self.mat_artifacts else {"artifact_handling": "annotate"}


@dataclass(frozen=True)
class WindowConfig:
    """Decision windows: each starts `offset_s` after the cue; `standard_s` is one of `lengths_s`."""

    offset_s: float
    lengths_s: list[float]
    standard_s: float

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> "WindowConfig":
        windows = cls(offset_s=float(cfg["offset_s"]), lengths_s=[float(w) for w in cfg["lengths_s"]],
                      standard_s=float(cfg["standard_s"]))
        if windows.offset_s < 0:
            raise ValueError(f"offset_s must be >= 0, got {windows.offset_s}")
        if not windows.lengths_s or min(windows.lengths_s) <= 0:
            raise ValueError(f"lengths_s must be positive and non-empty, got {windows.lengths_s}")
        if len(set(windows.lengths_s)) != len(windows.lengths_s):
            raise ValueError(f"a window length is listed twice: {windows.lengths_s}")
        if windows.standard_s not in windows.lengths_s:
            raise ValueError(f"standard_s {windows.standard_s} is not in lengths_s {windows.lengths_s}")
        return windows

    def start_s(self, cue_s: float) -> float:
        """Window start after the MOABB event (trial start)."""
        return cue_s + self.offset_s


@dataclass(frozen=True)
class SessionSplit:
    """Runs of one subject, split by session. `test` must never influence any fitting or choice."""

    train: list[mne.io.BaseRaw]
    test: list[mne.io.BaseRaw]


def get_dataset(name: str, **options: Any) -> BaseDataset:
    """MOABB dataset by class name, e.g. 'BNCI2014_001'; `options` go to its constructor."""
    dataset_cls = getattr(moabb.datasets, name, None)
    if not (isinstance(dataset_cls, type) and issubclass(dataset_cls, BaseDataset)):
        raise ValueError(f"{name!r} is not a MOABB dataset")
    return dataset_cls(**options)


@contextmanager
def data_dir_env(data_dir: Path) -> Iterator[None]:
    """Point MOABB downloads to `data_dir` for the block, without touching MNE's config file."""
    previous = os.environ.get(_MNE_DATA_ENV)
    os.environ[_MNE_DATA_ENV] = str(data_dir)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_MNE_DATA_ENV, None)
        else:
            os.environ[_MNE_DATA_ENV] = previous


def load_subject(dataset: BaseDataset, subject: int, data_dir: Path) -> Sessions:
    """{session: [raw per run]} in recording order; downloads if needed."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with data_dir_env(data_dir):
        sessions = dataset.get_data(subjects=[subject])[subject]
    return {session: [runs[key] for key in sorted(runs, key=int)] for session, runs in sessions.items()}


def split_sessions(sessions: Mapping[str, list[mne.io.BaseRaw]], train: list[str], test: list[str]) -> SessionSplit:
    """Split runs by session name; every session must be on exactly one side (MOABB renames sessions between
    versions, and an ignored or double-assigned session would leak test data)."""
    if not train or not test:
        raise ValueError("both train and test sessions must be given")
    if len(set(train)) != len(train) or len(set(test)) != len(test):
        raise ValueError(f"a session is listed twice: train={train}, test={test}")
    if overlap := set(train) & set(test):
        raise ValueError(f"sessions in both train and test: {sorted(overlap)}")
    available = set(sessions)
    if missing := (set(train) | set(test)) - available:
        raise KeyError(f"sessions not in data: {sorted(missing)}; available: {sorted(available)}")
    if unassigned := available - set(train) - set(test):
        raise ValueError(f"sessions assigned to neither train nor test: {sorted(unassigned)}")
    return SessionSplit(
        train=[run for name in train for run in sessions[name]],
        test=[run for name in test for run in sessions[name]],
    )


def require_train_sessions(sessions: list[str], cfg: DatasetConfig) -> None:
    """Raise if an analysis that informs choices (plots, checks) asks for a test session."""
    if used := set(sessions) & set(cfg.test_sessions):
        raise ValueError(f"test-only sessions requested: {sorted(used)}")
    if unknown := set(sessions) - set(cfg.train_sessions):
        raise ValueError(f"sessions not in the training set: {sorted(unknown)}")


def class_events(raw: mne.io.BaseRaw, event_id: Mapping[str, int]) -> np.ndarray:
    events = mne.find_events(raw, shortest_event=1, verbose=False)
    return events[np.isin(events[:, 2], list(event_id.values()))]


def event_times_s(raw: mne.io.BaseRaw, event_id: Mapping[str, int]) -> np.ndarray:
    """Event onsets in seconds from the start of the run."""
    return (class_events(raw, event_id)[:, 0] - raw.first_samp) / raw.info["sfreq"]


def trial_counts(runs: list[mne.io.BaseRaw], event_id: Mapping[str, int]) -> Counter[str]:
    names = {code: name for name, code in event_id.items()}
    counts: Counter[str] = Counter()
    for raw in runs:
        events = mne.find_events(raw, shortest_event=1, verbose=False)
        counts.update(names[code] for code in events[:, 2] if code in names)
    return counts


def epoch_runs(
    runs: list[mne.io.BaseRaw],
    event_id: Mapping[str, int],
    tmin: float,
    tmax: float,
    baseline: tuple[float, float] | None = None,
) -> mne.Epochs:
    """EEG epochs concatenated over runs; filter the continuous runs before calling."""
    epochs = []
    for raw in runs:
        events = class_events(raw, event_id)
        if len(events):
            epochs.append(
                mne.Epochs(raw, events, dict(event_id), tmin, tmax, baseline=baseline, picks="eeg",
                           on_missing="ignore", preload=True, verbose=False)
            )
    if not epochs:
        raise ValueError("no events of the given classes in these runs")
    return mne.concatenate_epochs(epochs, verbose=False)


def window_samples(length_s: float, sfreq: float) -> int:
    n = round(length_s * sfreq)
    if n < 1:
        raise ValueError(f"a {length_s} s window at {sfreq} Hz holds no sample")
    return n


@dataclass(frozen=True)
class Trials:
    """One fixed-length window per trial, trials in recording order (runs in the order given)."""

    X: np.ndarray  # trials x channels x samples
    y: np.ndarray  # class name per trial
    artifact: np.ndarray  # expert artifact mark per trial; never used to drop trials
    run: np.ndarray  # run index

    def __len__(self) -> int:
        return len(self.y)

    def select(self, mask: np.ndarray) -> "Trials":
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.y.shape:
            raise ValueError(f"mask has shape {mask.shape}, need {self.y.shape}")
        return Trials(X=self.X[mask], y=self.y[mask], artifact=self.artifact[mask], run=self.run[mask])


def annotation_spans_s(raw: mne.io.BaseRaw, label: str) -> np.ndarray:
    """(start, stop) in seconds from the run start of every `label` annotation; shape (n, 2)."""
    annotations = raw.annotations
    mask = annotations.description == label
    # Onsets count from the measurement date; sample 0 of the run lies `first_time` after it.
    start = annotations.onset[mask] - raw.first_time
    return np.column_stack([start, start + annotations.duration[mask]])


def extract_windows(
    runs: list[mne.io.BaseRaw],
    event_id: Mapping[str, int],
    start_s: float,
    length_s: float,
    trial_span_s: tuple[float, float],
    artifact_label: str,
    picks: str | list[str] = "eeg",
) -> Trials:
    """Window [event + start_s, event + start_s + length_s) of every trial, sliced from the continuous runs.

    A trial is marked as an artifact if an `artifact_label` annotation overlaps its `trial_span_s`. Raises if a
    window leaves its run rather than silently dropping a trial.
    """
    if not runs:
        raise ValueError("no runs given")
    sfreq = runs[0].info["sfreq"]
    if any(raw.info["sfreq"] != sfreq for raw in runs):
        raise ValueError("runs have different sampling rates")
    n_samples = window_samples(length_s, sfreq)
    offset = round(start_s * sfreq)
    names = {code: name for name, code in event_id.items()}

    X, y, artifact, run_index = [], [], [], []
    for i, raw in enumerate(runs):
        events = class_events(raw, event_id)
        if not len(events):
            continue
        onsets = events[:, 0] - raw.first_samp
        starts = onsets + offset
        if starts.min() < 0 or starts.max() + n_samples > raw.n_times:
            raise ValueError(f"run {i}: a window [{start_s}, {start_s + length_s}) s after its event leaves the run")
        signal = raw.get_data(picks=picks)
        X.extend(signal[:, start:start + n_samples] for start in starts)
        y.extend(names[code] for code in events[:, 2])
        artifact.extend(_overlaps(onsets / sfreq, trial_span_s, annotation_spans_s(raw, artifact_label)))
        run_index.extend([i] * len(events))
    if not y:
        raise ValueError("no events of the given classes in these runs")
    return Trials(X=np.stack(X), y=np.array(y), artifact=np.array(artifact, dtype=bool), run=np.array(run_index))


def _overlaps(onsets_s: np.ndarray, span_s: tuple[float, float], spans: np.ndarray) -> np.ndarray:
    lo = onsets_s[:, np.newaxis] + span_s[0]
    hi = onsets_s[:, np.newaxis] + span_s[1]
    return np.any((spans[np.newaxis, :, 0] < hi) & (spans[np.newaxis, :, 1] > lo), axis=1)


def split_runs(raw: mne.io.BaseRaw, event_id: Mapping[str, int], trials_per_run: int) -> list[mne.io.BaseRaw]:
    """Cut one continuous raw into runs of `trials_per_run` trials, halfway between runs (desc_2b.pdf).
    Raises if the trials do not form whole runs or a cut does not fall in a break."""
    if trials_per_run < 1:
        raise ValueError(f"trials_per_run must be positive, got {trials_per_run}")
    events = class_events(raw, event_id)
    if len(events) == 0 or len(events) % trials_per_run:
        raise ValueError(f"{len(events)} trials do not form whole runs of {trials_per_run}")
    n_runs = len(events) // trials_per_run
    if n_runs == 1:
        return [raw]
    onsets_s = (events[:, 0] - raw.first_samp) / raw.info["sfreq"]
    gaps = np.diff(onsets_s)
    at_cut = np.zeros(len(gaps), dtype=bool)
    at_cut[trials_per_run - 1::trials_per_run] = True
    if gaps[at_cut].min() <= gaps[~at_cut].max():
        raise ValueError(f"a cut between runs of {trials_per_run} trials falls inside a run: break "
                         f"{gaps[at_cut].min():.2f} s vs within-run spacing up to {gaps[~at_cut].max():.2f} s")
    cuts = onsets_s[:-1][at_cut] + gaps[at_cut] / 2
    edges = [0.0, *cuts, raw.times[-1]]
    return [raw.copy().crop(start, stop, include_tmax=(stop == edges[-1]))
            for start, stop in zip(edges[:-1], edges[1:])]


def annotate_mat_artifacts(raw: mne.io.BaseRaw, run: Any, event_id: Mapping[str, int], onset_s: float,
                           duration_s: float, label: str = ARTIFACT_LABEL) -> mne.io.BaseRaw:
    """Copy with a `label` annotation on every trial the BNCI .mat struct `run` flags in `artifacts`.
    The struct's trial positions must equal the raw's class events."""
    events = class_events(raw, event_id)
    trial = np.atleast_1d(run.trial).astype(int) - 1  # absolute sample numbers, as MNE events
    flags = np.atleast_1d(run.artifacts).astype(bool)
    if len(trial) != len(events) or not np.array_equal(np.sort(trial), np.sort(events[:, 0])):
        raise ValueError(f"the .mat struct's {len(trial)} trial positions differ from the raw's {len(events)} events")
    if len(flags) != len(trial):
        raise ValueError(f"{len(flags)} artifact flags for {len(trial)} trials")
    if np.any(raw.annotations.description == label):
        raise ValueError(f"the raw already carries {label!r} annotations")
    # Onsets relative to the raw's first sample, anchored like MOABB's so `annotation_spans_s` reads both alike.
    onset = (trial[flags] - raw.first_samp) / raw.info["sfreq"] + onset_s
    existing = raw.annotations
    out = raw.copy()
    out.set_annotations(mne.Annotations(np.concatenate([existing.onset - raw.first_time, onset]),
                                        [*existing.duration, *([duration_s] * len(onset))],
                                        [*existing.description, *([label] * len(onset))]))
    return out


def mat_struct(path: Path, index: int) -> Any:
    runs = np.atleast_1d(loadmat(path, struct_as_record=False, squeeze_me=True)["data"])
    if not 0 <= index < len(runs):
        raise IndexError(f"{path.name} holds {len(runs)} structs, index {index} requested")
    return runs[index]


def load_runs(dataset: BaseDataset, subject: int, cfg: DatasetConfig) -> Sessions:
    """`load_subject` plus artifact marks from .mat files (`mat_artifacts`) and run cutting (`trials_per_run`)."""
    sessions = load_subject(dataset, subject, cfg.data_dir)
    if cfg.mat_artifacts:
        duration_s = cfg.imagery_end_s - cfg.cue_s  # same trial span as MOABB's 2a annotations
        for session, (file, index) in cfg.mat_artifacts.items():
            raws = sessions[session]
            if len(raws) != 1:
                raise ValueError(f"session {session!r} has {len(raws)} raws; marks from a .mat struct need one")
            struct = mat_struct(subject_file(dataset, cfg, file, subject), index)
            sessions[session] = [annotate_mat_artifacts(raws[0], struct, dataset.event_id, cfg.cue_s, duration_s)]
    if cfg.trials_per_run:
        for session, trials_per_run in cfg.trials_per_run.items():
            raws = sessions[session]
            if len(raws) != 1:
                raise ValueError(f"session {session!r} already has {len(raws)} runs; trials_per_run needs one raw")
            sessions[session] = split_runs(raws[0], dataset.event_id, trials_per_run)
    return sessions


def load_split(cfg: DatasetConfig, subject: int, **dataset_options: Any) -> SessionSplit:
    sessions = load_runs(get_dataset(cfg.name, **dataset_options), subject, cfg)
    return split_sessions(sessions, cfg.train_sessions, cfg.test_sessions)


def subject_file(dataset: BaseDataset, cfg: DatasetConfig, file: str, subject: int) -> Path:
    """The file named `file` (with {subject}) among the files MOABB loads for `subject`."""
    name = file.format(subject=subject)
    with data_dir_env(cfg.data_dir):
        matches = [Path(path) for path in dataset.data_path(subject) if Path(path).name == name]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {name} among the files of subject {subject}, found {len(matches)}")
    return matches[0]


def calibration_file(dataset: BaseDataset, cfg: DatasetConfig, files: Mapping[str, str], session: str,
                     subject: int) -> Path:
    """The .mat file with `session`'s EOG calibration block; training sessions only (it fits coefficients)."""
    require_train_sessions([session], cfg)
    return subject_file(dataset, cfg, files[session], subject)


def load_calibration_run(path: Path, info: mne.Info) -> mne.io.RawArray:
    """Last trial-less run of a BNCI 2a .mat file: the eye-movement calibration block (desc_2a.pdf), which MOABB
    skips. `info` describes the file's channels (without stim)."""
    runs = np.atleast_1d(loadmat(path, struct_as_record=False, squeeze_me=True)["data"])
    calibration = [run for run in runs if np.size(run.trial) == 0]
    if not calibration:
        raise ValueError(f"{path.name}: no run without trials")
    run = calibration[-1]
    if run.X.shape[1] != len(info.ch_names) or run.fs != info["sfreq"]:
        raise ValueError(f"{path.name}: run has {run.X.shape[1]} channels at {run.fs} Hz, info has "
                         f"{len(info.ch_names)} at {info['sfreq']} Hz")
    return mne.io.RawArray(run.X.T * MICROVOLT, info, verbose=False)
