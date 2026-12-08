import platform
import re
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest

from mi_latency import sysinfo

SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")


# --- parsers -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("requirement", "name"),
    [
        ("torch>=2.14.1", "torch"),
        ("scikit-learn==1.9.1", "scikit-learn"),
        ("mne", "mne"),
        ("  pandas >= 3.0 ", "pandas"),
        ("braindecode[extra]>=1.8", "braindecode"),
        ('pylsl>=1.18; python_version >= "3.10"', "pylsl"),
        ("pkg @ https://example.org/pkg.whl", "pkg"),
        ("numpy~=2.5", "numpy"),
        ("scipy!=1.0", "scipy"),
    ],
)
def test_parse_requirement_name(requirement, name):
    assert sysinfo.parse_requirement_name(requirement) == name


@pytest.mark.parametrize(
    ("output", "plan"),
    [
        ("Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)", "Balanced"),
        ("Power Scheme GUID: 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (High performance)\n", "High performance"),
        ("GUID схемы питания: 381b4222-f694-41f0-9685-ff5bb260df2e  (Сбалансированная)", "Сбалансированная"),
        ("", None),
        ("no parentheses here", None),
    ],
)
def test_parse_power_plan(output, plan):
    assert sysinfo.parse_power_plan(output) == plan


def test_parse_linux_cpu_model_takes_first_entry():
    text = "processor\t: 0\nmodel name\t: AMD Ryzen 7 5800H\n\nprocessor\t: 1\nmodel name\t: AMD Ryzen 7 5800H\n"
    assert sysinfo.parse_linux_cpu_model(text) == "AMD Ryzen 7 5800H"


@pytest.mark.parametrize("text", ["", "processor\t: 0\nvendor_id\t: GenuineIntel\n"])
def test_parse_linux_cpu_model_missing(text):
    assert sysinfo.parse_linux_cpu_model(text) is None


# --- cpu model ---------------------------------------------------------------


def test_cpu_model_on_this_machine_is_not_empty():
    assert sysinfo.cpu_model().strip()


def test_cpu_model_falls_back_when_lookup_fails(monkeypatch):
    def broken():
        raise OSError("registry unavailable")

    monkeypatch.setattr(sysinfo, "_platform_cpu_model", broken)
    monkeypatch.setattr(platform, "processor", lambda: "x86_64")
    assert sysinfo.cpu_model() == "x86_64"


def test_cpu_model_unknown_when_nothing_available(monkeypatch):
    monkeypatch.setattr(sysinfo, "_platform_cpu_model", lambda: None)
    monkeypatch.setattr(platform, "processor", lambda: "")
    assert sysinfo.cpu_model() == sysinfo.UNKNOWN


# --- power -------------------------------------------------------------------


@pytest.mark.parametrize("plugged", [True, False, None])
def test_on_ac_power_reports_battery_state(monkeypatch, plugged):
    monkeypatch.setattr(sysinfo.psutil, "sensors_battery", lambda: SimpleNamespace(power_plugged=plugged))
    assert sysinfo.on_ac_power() is plugged


def test_on_ac_power_none_without_battery(monkeypatch):
    monkeypatch.setattr(sysinfo.psutil, "sensors_battery", lambda: None)
    assert sysinfo.on_ac_power() is None


def test_power_plan_none_off_windows(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert sysinfo.power_plan() is None


def test_power_plan_none_when_powercfg_fails(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(sysinfo, "_run", lambda cmd, cwd=None: None)
    assert sysinfo.power_plan() is None


# --- subprocess helper -------------------------------------------------------


def test_run_returns_none_when_binary_missing():
    assert sysinfo._run(["definitely-not-a-real-binary-mi-latency"]) is None


def test_run_returns_none_on_timeout(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="git", timeout=1)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert sysinfo._run(["git", "status"]) is None


# --- git ---------------------------------------------------------------------


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def git_repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.org")
    _git(tmp_path, "config", "user.name", "test")
    (tmp_path / "file.txt").write_text("a", encoding="utf-8")
    _git(tmp_path, "add", "file.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


@needs_git
def test_git_commit_outside_repo(tmp_path):
    assert sysinfo.git_commit(tmp_path) == (sysinfo.UNKNOWN, None)


@needs_git
def test_git_commit_repo_without_commits(tmp_path):
    _git(tmp_path, "init", "-q")
    assert sysinfo.git_commit(tmp_path) == (sysinfo.UNKNOWN, None)


@needs_git
def test_git_commit_clean_repo(git_repo):
    sha, dirty = sysinfo.git_commit(git_repo)
    assert SHA_PATTERN.match(sha)
    assert dirty is False


@needs_git
def test_git_commit_dirty_after_tracked_change(git_repo):
    (git_repo / "file.txt").write_text("b", encoding="utf-8")
    assert sysinfo.git_commit(git_repo, paths=())[1] is True


@needs_git
def test_git_commit_untracked_file_is_dirty(git_repo):
    (git_repo / "src").mkdir()
    (git_repo / "src" / "new_script.py").write_text("x = 1", encoding="utf-8")
    assert sysinfo.git_commit(git_repo, paths=("src",))[1] is True
    assert sysinfo.git_commit(git_repo, paths=())[1] is True


@needs_git
def test_git_commit_untracked_outside_paths_is_clean(git_repo):
    (git_repo / "notes.md").write_text("x", encoding="utf-8")
    assert sysinfo.git_commit(git_repo, paths=("src",))[1] is False


@needs_git
def test_git_commit_ignored_files_are_clean(git_repo):
    (git_repo / ".gitignore").write_text("cache/\n", encoding="utf-8")
    _git(git_repo, "add", ".gitignore")
    _git(git_repo, "commit", "-q", "-m", "ignore")
    (git_repo / "cache").mkdir()
    (git_repo / "cache" / "x.pyc").write_text("x", encoding="utf-8")
    assert sysinfo.git_commit(git_repo, paths=())[1] is False


def test_result_affecting_paths_include_environment_pins():
    assert {"src", "configs", "uv.lock", ".python-version"} <= set(sysinfo.RESULT_AFFECTING_PATHS)


# --- packages ----------------------------------------------------------------


def test_package_versions_installed_and_missing():
    versions = sysinfo.package_versions(["pytest", "definitely-not-installed-mi-latency"])
    assert versions["pytest"] == pytest.__version__
    assert versions["definitely-not-installed-mi-latency"] == sysinfo.NOT_INSTALLED


def test_package_versions_empty():
    assert sysinfo.package_versions([]) == {}


def test_project_dependencies_include_core_packages():
    deps = sysinfo.project_dependencies()
    assert {"torch", "moabb", "pyriemann", "braindecode", "psutil"} <= set(deps)


def test_project_dependencies_unknown_distribution():
    assert sysinfo.project_dependencies("definitely-not-installed-mi-latency") == []


# --- collect_sysinfo ---------------------------------------------------------


def test_collect_sysinfo_is_flat_and_complete():
    info = sysinfo.collect_sysinfo()
    expected = {
        "git_commit", "git_dirty", "cpu_model", "cpu_physical_cores", "cpu_logical_cores",
        "ram_total_gib", "os", "python", "power_plan", "on_ac_power",
    }
    assert expected <= info.keys()
    assert all(value is None or isinstance(value, (str, int, float, bool)) for value in info.values())
    assert {f"pkg_{name}" for name in sysinfo.project_dependencies()} <= info.keys()
    assert info["python"] == platform.python_version()
    assert info["ram_total_gib"] > 0
    assert info["cpu_logical_cores"] >= info["cpu_physical_cores"] >= 1


def test_collect_sysinfo_explicit_packages(tmp_path):
    info = sysinfo.collect_sysinfo(repo=tmp_path, packages=["pytest"])
    assert [key for key in info if key.startswith("pkg_")] == ["pkg_pytest"]
    assert info["git_commit"] == sysinfo.UNKNOWN


@needs_git
def test_git_commit_dirty_only_counts_given_paths(git_repo):
    (git_repo / "src").mkdir()
    (git_repo / "src" / "code.py").write_text("x = 1", encoding="utf-8")
    (git_repo / "notes.md").write_text("n", encoding="utf-8")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-q", "-m", "more")
    (git_repo / "notes.md").write_text("edited", encoding="utf-8")
    assert sysinfo.git_commit(git_repo, paths=("src",))[1] is False
    assert sysinfo.git_commit(git_repo, paths=())[1] is True
    (git_repo / "src" / "code.py").write_text("x = 2", encoding="utf-8")
    assert sysinfo.git_commit(git_repo, paths=("src",))[1] is True


@needs_git
def test_git_commit_missing_path_is_clean(git_repo):
    assert sysinfo.git_commit(git_repo, paths=("does-not-exist",))[1] is False


def test_library_versions_cover_dependencies_and_transitive_packages():
    versions = sysinfo.library_versions()
    assert versions["python"] == platform.python_version()
    names = [*sysinfo.project_dependencies(), *sysinfo.TRANSITIVE_RESULT_PACKAGES]
    assert set(versions) == {"python"} | {f"pkg_{name}" for name in names}
    assert all(versions[f"pkg_{name}"] != sysinfo.NOT_INSTALLED for name in names)


def test_library_versions_explicit_and_missing_packages():
    versions = sysinfo.library_versions(["numpy", "surely-not-a-real-package"])
    assert set(versions) == {"python", "pkg_numpy", "pkg_surely-not-a-real-package"}
    assert versions["pkg_surely-not-a-real-package"] == sysinfo.NOT_INSTALLED
    assert sysinfo.library_versions([]) == {"python": platform.python_version()}


# --- runtime state (per-row CPU frequency and timer) -------------------------------------------------------


def fake_clock(readings):
    values = iter(readings)
    return lambda: next(values)


@pytest.mark.parametrize(
    ("freq", "expected"),
    [
        (SimpleNamespace(current=3195.0, min=0.0, max=4001.0), (3195.0, 4001.0)),
        (SimpleNamespace(current=0.0, min=0.0, max=0.0), (None, None)),  # psutil's "unknown"
        (None, (None, None)),
    ],
)
def test_cpu_frequency_values_and_unknowns(monkeypatch, freq, expected):
    monkeypatch.setattr(sysinfo.psutil, "cpu_freq", lambda: freq)
    info = sysinfo.cpu_frequency_mhz()
    assert (info["cpu_freq_current_mhz"], info["cpu_freq_max_mhz"]) == expected


def test_cpu_frequency_unsupported_platform(monkeypatch):
    def unsupported():
        raise NotImplementedError

    monkeypatch.setattr(sysinfo.psutil, "cpu_freq", unsupported)
    assert sysinfo.cpu_frequency_mhz() == {"cpu_freq_current_mhz": None, "cpu_freq_max_mhz": None}


def test_measured_step_is_the_smallest_change():
    # steps: 0 -> 300 (after repeats), 300 -> 400, 400 -> 600
    clock = fake_clock([0, 0, 0, 300, 300, 400, 400, 400, 600])
    assert sysinfo.measured_timer_step_ns(clock, n_steps=3, max_reads=10) == 100


def test_measured_step_one_change():
    assert sysinfo.measured_timer_step_ns(fake_clock([5, 5, 105]), n_steps=1, max_reads=10) == 100


def test_measured_step_none_for_a_stuck_clock():
    assert sysinfo.measured_timer_step_ns(lambda: 42, n_steps=2, max_reads=50) is None


def test_measured_step_none_when_change_comes_after_max_reads():
    # the change is at the 4th read after the start; only 3 are allowed
    assert sysinfo.measured_timer_step_ns(fake_clock([0, 0, 0, 0, 1]), n_steps=1, max_reads=3) is None


@pytest.mark.parametrize(("n_steps", "max_reads"), [(0, 10), (1, 0), (-1, 10)])
def test_measured_step_rejects_bad_counts(n_steps, max_reads):
    with pytest.raises(ValueError):
        sysinfo.measured_timer_step_ns(lambda: 0, n_steps=n_steps, max_reads=max_reads)


def test_timer_info_on_this_machine():
    info = sysinfo.timer_info()
    assert info["timer_clock"] == "perf_counter"
    assert info["timer_implementation"]
    assert info["timer_resolution_ns"] > 0
    # the measured step cannot be finer than one nanosecond, the unit of perf_counter_ns
    assert info["timer_measured_step_ns"] >= 1


def test_runtime_state_is_flat_and_complete():
    state = sysinfo.runtime_state()
    assert set(state) == {"cpu_freq_current_mhz", "cpu_freq_max_mhz", "timer_clock", "timer_implementation",
                          "timer_resolution_ns", "timer_measured_step_ns"}
    assert all(value is None or isinstance(value, (str, int, float)) for value in state.values())
    assert not set(state) & set(sysinfo.collect_sysinfo(packages=[]))  # no column twice in a row


# --- power-slider mode (Windows laptops with only the Balanced plan) --------------------------------------------


@pytest.mark.parametrize(
    ("guid", "name"),
    [
        ("ded574b5-45a0-4f42-8737-46345c09c238", "Best Performance"),
        ("{DED574B5-45A0-4F42-8737-46345C09C238}", "Best Performance"),  # braces and upper case as in INF files
        ("3af9B8d9-7c97-431d-ad78-34a8bfea439f", "Better Performance"),
        ("961cc777-2547-4f9d-8174-7d86181b8a7a", "Better Battery"),
        ("00000000-0000-0000-0000-000000000000", "00000000-0000-0000-0000-000000000000"),  # not interpreted
        ("", ""),
    ],
)
def test_power_mode_name(guid, name):
    assert sysinfo.power_mode_name(guid) == name


def test_power_mode_none_off_windows(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert sysinfo.power_mode_ac() is None


@pytest.mark.skipif(platform.system() != "Windows", reason="Windows registry")
def test_power_mode_on_this_machine_is_a_string_or_none():
    mode = sysinfo.power_mode_ac()
    assert mode is None or (isinstance(mode, str) and mode)
    assert "power_mode_ac" in sysinfo.collect_sysinfo(packages=[])


# --- actual processor performance per block (Windows PDH counters) ----------------------------------------------


def test_counter_paths_total_and_pinned():
    total = sysinfo.processor_counter_paths(None)
    assert set(total) == {"cpu_perf_total_pct", "cpu_nominal_mhz"}
    pinned = sysinfo.processor_counter_paths(2)
    assert pinned["cpu_perf_pinned_pct"] == r"\Processor Information(0,2)\% Processor Performance"
    with pytest.raises(ValueError):
        sysinfo.processor_counter_paths(-1)


class FakeQuery:
    closed = []

    def __init__(self, paths, fail_on=None):
        if fail_on == "open":
            raise OSError("no pdh")
        self.paths, self.fail_on, self.collects = paths, fail_on, 0

    def collect(self):
        self.collects += 1
        if (self.fail_on, self.collects) in {("first", 1), ("second", 2)}:
            raise OSError("collect failed")

    def values(self):
        if self.fail_on == "values":
            raise OSError("bad value")
        return {key: 100.0 + i for i, key in enumerate(self.paths)}

    def close(self):
        FakeQuery.closed.append(self)


def use_fake_query(monkeypatch, fail_on=None):
    FakeQuery.closed = []
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(sysinfo, "_PdhQuery", lambda paths: FakeQuery(paths, fail_on))


def test_values_cover_the_block_and_query_is_closed(monkeypatch):
    use_fake_query(monkeypatch)
    with sysinfo.processor_performance(2) as perf:
        assert set(perf) == {"cpu_perf_total_pct", "cpu_nominal_mhz", "cpu_perf_pinned_pct"}
        assert all(value is None for value in perf.values())  # filled only when the block ends
    assert perf == {"cpu_perf_total_pct": 100.0, "cpu_nominal_mhz": 101.0, "cpu_perf_pinned_pct": 102.0}
    assert len(FakeQuery.closed) == 1 and FakeQuery.closed[0].collects == 2


def test_unpinned_block_has_no_pinned_value(monkeypatch):
    use_fake_query(monkeypatch)
    with sysinfo.processor_performance(None) as perf:
        pass
    assert perf["cpu_perf_pinned_pct"] is None and perf["cpu_perf_total_pct"] == 100.0


@pytest.mark.parametrize("fail_on", ["open", "first", "second", "values"])
def test_pdh_failures_leave_values_missing_but_do_not_stop_the_block(monkeypatch, fail_on):
    use_fake_query(monkeypatch, fail_on)
    ran = []
    with sysinfo.processor_performance(2) as perf:
        ran.append(True)
    assert ran and all(value is None for value in perf.values())
    assert len(FakeQuery.closed) == (0 if fail_on in ("open",) else 1)


def test_exception_in_block_propagates_and_closes_the_query(monkeypatch):
    use_fake_query(monkeypatch)
    with pytest.raises(RuntimeError, match="inside"):
        with sysinfo.processor_performance(2):
            raise RuntimeError("inside")
    assert len(FakeQuery.closed) == 1


def test_processor_performance_off_windows(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    with sysinfo.processor_performance(2) as perf:
        pass
    assert all(value is None for value in perf.values())


@pytest.mark.skipif(platform.system() != "Windows", reason="Windows PDH counters")
def test_processor_performance_on_this_machine():
    cpu = sysinfo.psutil.Process().cpu_affinity()[0]
    process = sysinfo.psutil.Process()
    old = process.cpu_affinity()
    process.cpu_affinity([cpu])
    try:
        with sysinfo.processor_performance(cpu) as perf:
            end = time.perf_counter() + 0.05
            while time.perf_counter() < end:  # keep the pinned CPU busy, so its counter has work to report
                pass
    finally:
        process.cpu_affinity(old)
    assert perf["cpu_nominal_mhz"] > 0
    assert perf["cpu_perf_total_pct"] > 0 and perf["cpu_perf_pinned_pct"] > 0
