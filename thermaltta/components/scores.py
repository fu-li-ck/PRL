from __future__ import annotations

import torch

import torch.nn as nn

import torch.nn.functional as F

class PredictionHeadTap:
    """Capture one module's raw output during the detector's existing forward."""

    def __init__(self, module: nn.Module) -> None:
        self.outputs: list[torch.Tensor] = []
        self._handle = module.register_forward_hook(self._record)

    def _record(self, _module, _inputs, output) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError("prediction head tap requires a tensor output")
        self.outputs.append(output)

    def clear(self) -> None:
        self.outputs.clear()

    def take(self, *, size: tuple[int, int] | None = None,
             dtype: torch.dtype | None = None) -> torch.Tensor:
        if len(self.outputs) != 1:
            raise RuntimeError(
                f"expected exactly one tapped head output, observed {len(self.outputs)}"
            )
        value = self.outputs.pop()
        if dtype is not None:
            value = value.to(dtype=dtype)
        if size is not None and value.shape[-2:] != size:
            value = F.interpolate(
                value, size=size, mode="bilinear", align_corners=False
            )
        return value

    def close(self) -> None:
        self._handle.remove()

    def __enter__(self) -> "PredictionHeadTap":
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.close()
