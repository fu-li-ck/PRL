from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

import torch

import torch.nn as nn

from thermaltta.contracts import DetectorOutput

@runtime_checkable
class DetectorProtocol(Protocol):
    module: nn.Module
    forward_count: int
    deployment_probability_threshold: float
    threshold_comparison: Literal["gt", "ge"]
    source_fingerprint: str

    def infer(self, image: torch.Tensor) -> DetectorOutput:
        ...

    def close(self) -> None:
        ...
