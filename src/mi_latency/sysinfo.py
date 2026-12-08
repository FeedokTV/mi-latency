"""Hardware, software and code-version info attached to every results row.

Usage: uv run python -m mi_latency.sysinfo
"""

import json
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

import psutil

from mi_latency.config import REPO_ROOT

PROJECT_DISTRIBUTION = "mi-latency"
# Only changes under these paths mark a run as "dirty".
RESULT_AFFECTING_PATHS = ("src", "configs", "pyproject.toml", "uv.lock", ".python-version")
# Transitive dependencies whose versions can change results.
TRANSITIVE_RESULT_PACKAGES = ("numpy", "skorch")
UNKNOWN = "unknown"
NOT_INSTALLED = "not installed"

_BYTES_PER_GIB = 1024**3
_NS_PER_S = 1e9
_SUBPROCESS_TIMEOUT_S = 10
_TIMER_STEPS = 1000  # clock changes observed for the measured step
_TIMER_MAX_READS = 1_000_000  # reads without a change after which the clock counts as stuck
_WINDOWS_CPU_KEY = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
_POWER_SCHEMES_KEY = r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes"
_PDH_FMT_DOUBLE = 0x00000200  # pdh.h: return the counter value as a double
_PDH_FMT_NOCAP100 = 0x00008000  # pdh.h: do not cap percentages at 100 (performance can exceed 100 under boost)
# Power-slider overlay GUIDs (Microsoft Learn, "Customize the Windows performance power slider", provisioning table).
POWER_MODES = {
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "Better Battery",
    "3af9b8d9-7c97-431d-ad78-34a8bfea439f": "Better Performance",
    "ded574b5-45a0-4f42-8737-46345c09c238": "Best Performance",
}


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    """Stripped stdout of a command, or None if it fails for any reason."""
    try:
        result = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=_SUBPROCESS_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def parse_linux_cpu_model(cpuinfo: str) -> str | None:
    match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def _windows_cpu_model() -> str | None:
    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _WINDOWS_CPU_KEY) as key:
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    return str(value).strip() or None


def _platform_cpu_model() -> str | None:
    system = platform.system()
    if system == "Windows":
        return _windows_cpu_model()
    if system == "Linux":
        return parse_linux_cpu_model(Path("/proc/cpuinfo").read_text(encoding="utf-8"))
    if system == "Darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return None


def cpu_model() -> str:
    """Marketing name of the CPU; falls back to platform.processor()."""
    try:
        name = _platform_cpu_model()
    except OSError:
        name = None
    return name or platform.processor() or UNKNOWN


def parse_power_plan(powercfg_output: str) -> str | None:
    """Plan name from `powercfg /getactivescheme` output: '... GUID: <guid>  (Balanced)'."""
    match = re.search(r"\(([^()]+)\)\s*$", powercfg_output.strip())
    return match.group(1).strip() if match else None


def power_plan() -> str | None:
    if platform.system() != "Windows":
        return None
    output = _run(["powercfg", "/getactivescheme"])
    return parse_power_plan(output) if output else None


def power_mode_name(guid: str) -> str:
    """Name of a Windows power-slider overlay GUID, else the GUID itself."""
    guid = guid.strip().strip("{}").lower()
    return POWER_MODES.get(guid, guid)


def power_mode_ac() -> str | None:
    """Windows power-slider mode on mains power, from the registry; None elsewhere or if unreadable."""
    if platform.system() != "Windows":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _POWER_SCHEMES_KEY) as key:
            value, _ = winreg.QueryValueEx(key, "ActiveOverlayAcPowerScheme")
    except OSError:
        return None
    return power_mode_name(str(value))


def on_ac_power() -> bool | None:
    """None if there is no battery or the state is unknown."""
    try:
        battery = psutil.sensors_battery()
    except (NotImplementedError, OSError):
        return None
    return None if battery is None else battery.power_plugged


def cpu_frequency_mhz() -> dict[str, float | None]:
    """Current and max CPU frequency as psutil reports it, None where unknown (psutil reports 0)."""
    try:
        freq = psutil.cpu_freq()
    except (NotImplementedError, OSError):
        freq = None
    current, maximum = (freq.current, freq.max) if freq is not None else (0.0, 0.0)
    return {"cpu_freq_current_mhz": current or None, "cpu_freq_max_mhz": maximum or None}


def measured_timer_step_ns(read_ns: Callable[[], int] = time.perf_counter_ns, n_steps: int = _TIMER_STEPS,
                           max_reads: int = _TIMER_MAX_READS) -> int | None:
    """Smallest observed increment of `read_ns` over `n_steps` changes; None if it is stuck for `max_reads` reads."""
    if n_steps < 1 or max_reads < 1:
        raise ValueError(f"need n_steps >= 1 and max_reads >= 1, got {n_steps} and {max_reads}")
    smallest = None
    for _ in range(n_steps):
        start = read_ns()
        for _ in range(max_reads):
            now = read_ns()
            if now != start:
                break
        else:
            return None
        step = now - start
        smallest = step if smallest is None else min(smallest, step)
    return smallest


def timer_info(clock: str = "perf_counter") -> dict[str, str | float | int | None]:
    """Implementation, reported resolution and measured step of the timing clock."""
    info = time.get_clock_info(clock)
    read_ns = getattr(time, f"{clock}_ns")
    return {"timer_clock": clock, "timer_implementation": info.implementation,
            "timer_resolution_ns": info.resolution * _NS_PER_S, "timer_measured_step_ns": measured_timer_step_ns(read_ns)}


class _PdhQuery:
    """Minimal Windows PDH query via ctypes, with English counter paths (independent of the system language)."""

    def __init__(self, paths: Mapping[str, str]):
        import ctypes
        from ctypes import wintypes

        self._ctypes, self._pdh = ctypes, ctypes.WinDLL("pdh")
        self._query, self._counters = wintypes.HANDLE(), {}
        self._check(self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)), "PdhOpenQueryW")
        try:
            for key, path in paths.items():
                counter = wintypes.HANDLE()
                self._check(self._pdh.PdhAddEnglishCounterW(self._query, path, None, ctypes.byref(counter)), path)
                self._counters[key] = counter
        except OSError:
            self.close()
            raise

    @staticmethod
    def _check(status: int, what: str) -> None:
        if status != 0:
            raise OSError(f"PDH {what} failed with status 0x{status & 0xFFFFFFFF:08x}")

    def collect(self) -> None:
        self._check(self._pdh.PdhCollectQueryData(self._query), "PdhCollectQueryData")

    def values(self) -> dict[str, float]:
        ctypes = self._ctypes

        class Value(ctypes.Structure):  # PDH_FMT_COUNTERVALUE: status, then an 8-byte aligned union
            _fields_ = [("status", ctypes.c_ulong), ("double", ctypes.c_double)]

        out = {}
        for key, counter in self._counters.items():
            value = Value()
            self._check(self._pdh.PdhGetFormattedCounterValue(counter, _PDH_FMT_DOUBLE | _PDH_FMT_NOCAP100, None,
                                                              ctypes.byref(value)), key)
            self._check(value.status, f"{key} value")
            out[key] = value.double
        return out

    def close(self) -> None:
        self._pdh.PdhCloseQuery(self._query)


def processor_counter_paths(cpu: int | None) -> dict[str, str]:
    """Counter paths for `processor_performance`; instance '0,cpu' assumes processor group 0 (<= 64 CPUs)."""
    paths = {"cpu_perf_total_pct": r"\Processor Information(_Total)\% Processor Performance",
             "cpu_nominal_mhz": r"\Processor Information(_Total)\Processor Frequency"}
    if cpu is not None:
        if cpu < 0:
            raise ValueError(f"logical CPU index must be >= 0, got {cpu}")
        paths["cpu_perf_pinned_pct"] = rf"\Processor Information(0,{cpu})\% Processor Performance"
    return paths


@contextmanager
def processor_performance(cpu: int | None = None) -> Iterator[dict[str, float | None]]:
    """Average '% Processor Performance' (total and logical CPU `cpu`) and nominal frequency over the block.
    The yielded dict is filled when the block ends; values stay None off Windows or if PDH fails."""
    paths = processor_counter_paths(cpu)
    result: dict[str, float | None] = dict.fromkeys([*paths, "cpu_perf_pinned_pct"])
    query = None
    if platform.system() == "Windows":
        try:
            query = _PdhQuery(paths)
        except OSError:
            query = None
        if query is not None:
            try:
                query.collect()
            except OSError:
                query.close()
                query = None
    try:
        yield result
        if query is not None:
            try:
                query.collect()
                result.update(query.values())
            except OSError:
                pass
    finally:
        if query is not None:
            query.close()


def runtime_state() -> dict[str, str | float | int | None]:
    """CPU frequency and timer fields, read at measurement time."""
    return cpu_frequency_mhz() | timer_info()


def git_commit(repo: Path = REPO_ROOT, paths: tuple[str, ...] = RESULT_AFFECTING_PATHS) -> tuple[str, bool | None]:
    """(commit sha, dirty): dirty if files under `paths` are modified, deleted or untracked (ignored files excluded)."""
    sha = _run(["git", "rev-parse", "HEAD"], cwd=repo)
    if sha is None:
        return UNKNOWN, None
    status = _run(["git", "status", "--porcelain", "--untracked-files=all", "--", *paths], cwd=repo)
    return sha, None if status is None else bool(status)


def parse_requirement_name(requirement: str) -> str:
    """Distribution name from a requirement string: 'torch>=2.1; python_version>"3"' -> 'torch'."""
    return re.split(r"[\s\[<>=!~;@]", requirement.strip(), maxsplit=1)[0]


def project_dependencies(distribution: str = PROJECT_DISTRIBUTION) -> list[str]:
    """Runtime dependencies declared in pyproject.toml (via installed metadata)."""
    try:
        requirements = metadata.requires(distribution) or []
    except metadata.PackageNotFoundError:
        return []
    return [parse_requirement_name(req) for req in requirements if "extra ==" not in req]


def package_versions(names: list[str]) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = NOT_INSTALLED
    return versions


def library_versions(packages: list[str] | None = None) -> dict[str, str]:
    """`python` and `pkg_<name>` columns: declared plus transitive result packages, or exactly `packages`."""
    names = [*project_dependencies(), *TRANSITIVE_RESULT_PACKAGES] if packages is None else packages
    return {"python": platform.python_version()} | {f"pkg_{name}": version
                                                     for name, version in package_versions(names).items()}


def collect_sysinfo(repo: Path = REPO_ROOT, packages: list[str] | None = None) -> dict[str, str | int | float | bool | None]:
    sha, dirty = git_commit(repo)
    memory = psutil.virtual_memory()
    info: dict[str, str | int | float | bool | None] = {
        "git_commit": sha,
        "git_dirty": dirty,
        "cpu_model": cpu_model(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gib": round(memory.total / _BYTES_PER_GIB, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "power_plan": power_plan(),
        "power_mode_ac": power_mode_ac(),
        "on_ac_power": on_ac_power(),
    }
    info.update(library_versions(packages))
    return info


if __name__ == "__main__":
    json.dump(collect_sysinfo() | runtime_state(), sys.stdout, indent=2)
    print()
