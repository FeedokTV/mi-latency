"""ShallowConvNet (Schirrmeister et al. 2017) via Braindecode's ShallowFBCSPNet."""

from braindecode.models import ShallowFBCSPNet

from mi_latency.decoders.deep import DeepDecoder


def make_shallow(seed: int, **settings) -> DeepDecoder:
    return DeepDecoder(ShallowFBCSPNet, **settings, seed=seed)
