from __future__ import annotations

import torch.nn as nn

def collect_prediction_head(net):
    """Select the final single-channel convolution used as prediction head.

    BasicIRSTD DNANet registers ``final4`` last and ACM registers the final
    classifier as the last convolution in ``head.block``.  Falling back to the
    last single-output convolution keeps the adapter architecture-agnostic
    while exposing only a tiny, auditable parameter set.
    """
    candidates = [
        (name, module)
        for name, module in net.named_modules()
        if isinstance(module, nn.Conv2d) and module.out_channels == 1
    ]
    if not candidates:
        raise ValueError("no single-channel convolutional prediction head")
    preferred_suffixes = (
        "core.mask_decoder.head.block.4", "mask_decoder.head.block.4",
        "core.output_0", "output_0",
        "core.outc", "outc",
        "core.final4", "final4", "core.final", "final",
        "core.head.block.4", "head.block.4",
    )
    for suffix in preferred_suffixes:
        for name, module in reversed(candidates):
            if name == suffix or name.endswith("." + suffix):
                return name, module
    return candidates[-1]
