"""Group delay of the causal band-pass across its pass band, one row per frequency.

    uv run python -m mi_latency.scripts.filter_delay --config configs/sanity_2a.yaml --seed 0
"""

import numpy as np
import pandas as pd

from mi_latency.cli import load_run
from mi_latency.config import resolve_path
from mi_latency.data import DatasetConfig, get_dataset, load_runs
from mi_latency.preprocessing import design_bandpass, group_delay_s

MS_PER_S = 1000


def passband_freqs(low_hz: float, high_hz: float, step_hz: float) -> np.ndarray:
    """Frequencies from low to high, both included, in `step_hz` steps."""
    if step_hz <= 0:
        raise ValueError(f"step must be positive, got {step_hz}")
    freqs = np.arange(low_hz, high_hz, step_hz)
    return np.append(freqs, high_hz)


def main() -> None:
    config, _, provenance = load_run(__doc__)
    cfg = DatasetConfig.from_dict(config["dataset"])
    pre, out_cfg = config["preprocessing"], config["filter_delay"]
    sessions = load_runs(get_dataset(cfg.name), cfg.subjects[0], cfg)
    sfreq = sessions[cfg.train_sessions[0]][0].info["sfreq"]

    low, high = pre["band_hz"]
    sos = design_bandpass(low, high, pre["filter_order"], sfreq)
    freqs = passband_freqs(low, high, out_cfg["freq_step_hz"])
    table = pd.DataFrame({
        "freq_hz": freqs,
        "group_delay_ms": group_delay_s(sos, sfreq, freqs) * MS_PER_S,
        "band_low_hz": low, "band_high_hz": high, "filter_order": pre["filter_order"], "sfreq_hz": sfreq,
        **provenance,
    })

    out = resolve_path(out_cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table[["freq_hz", "group_delay_ms"]].round(1).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
