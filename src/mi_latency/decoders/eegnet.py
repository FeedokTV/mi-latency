"""EEGNet (Lawhern et al. 2018) via Braindecode."""

from braindecode.models import EEGNet

from mi_latency.decoders.deep import DeepDecoder


def make_eegnet(seed: int, **settings) -> DeepDecoder:
    return DeepDecoder(EEGNet, **settings, seed=seed)
