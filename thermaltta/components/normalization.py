from __future__ import annotations

from dataclasses import dataclass

from typing import Literal

import torch

import torch.nn as nn

def freeze_parameters(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(False)

@dataclass
class _BNRestoreState:
    training: bool
    track_running_stats: bool
    running_mean: torch.Tensor | None
    running_var: torch.Tensor | None
    num_batches_tracked: torch.Tensor | None

class BatchNormPolicy:
    """Configure BN behavior and safely handle [1,C,1,1] activations."""

    def __init__(self, module: nn.Module, mode: Literal["adapt", "tent"]) -> None:
        if mode not in {"adapt", "tent"}:
            raise ValueError(f"unknown BatchNorm policy mode {mode!r}")
        self.module = module
        self.mode = mode
        self.singleton_fallback_events = 0
        self.singleton_fallback_layers: set[int] = set()
        self._handles = []
        self._source_buffers = {}
        self._configure()

    def _configure(self) -> None:
        if not any(isinstance(layer, nn.BatchNorm2d) for layer in self.module.modules()):
            raise ValueError(f"BatchNorm {self.mode} policy requires BatchNorm2d")
        if self.mode == "tent":
            self.module.train()
        else:
            self.module.eval()
        found = 0
        for layer in self.module.modules():
            if not isinstance(layer, nn.BatchNorm2d):
                continue
            found += 1
            source_mean = (
                None if layer.running_mean is None
                else layer.running_mean.detach().clone()
            )
            source_var = (
                None if layer.running_var is None
                else layer.running_var.detach().clone()
            )
            source_batches = (
                None if layer.num_batches_tracked is None
                else layer.num_batches_tracked.detach().clone()
            )
            self._source_buffers[id(layer)] = (
                source_mean, source_var, source_batches
            )
            layer.train()
            if self.mode == "tent":
                layer.track_running_stats = False
                layer.running_mean = None
                layer.running_var = None

            self._handles.append(
                layer.register_forward_pre_hook(self._before_singleton)
            )
            self._handles.append(layer.register_forward_hook(
                self._after_singleton, always_call=True
            ))
        if found == 0:
            raise ValueError(f"BatchNorm {self.mode} policy requires BatchNorm2d")

    def _before_singleton(self, layer: nn.BatchNorm2d, inputs) -> None:
        activation = inputs[0]
        layer._thermaltta_restore_state = None
        if activation.numel() // max(int(activation.shape[1]), 1) > 1:
            return
        mean, variance, batches = self._source_buffers[id(layer)]
        if mean is None or variance is None:
            raise RuntimeError(
                "batch-one singleton fallback requires source running statistics"
            )
        layer._thermaltta_restore_state = _BNRestoreState(
            training=layer.training,
            track_running_stats=layer.track_running_stats,
            running_mean=layer.running_mean,
            running_var=layer.running_var,
            num_batches_tracked=layer.num_batches_tracked,
        )
        layer.training = False
        layer.track_running_stats = True
        layer.running_mean = mean
        layer.running_var = variance
        layer.num_batches_tracked = batches
        self.singleton_fallback_events += 1
        self.singleton_fallback_layers.add(id(layer))

    @staticmethod
    def _after_singleton(layer: nn.BatchNorm2d, _inputs, _output) -> None:
        state = getattr(layer, "_thermaltta_restore_state", None)
        if state is None:
            return
        layer.training = state.training
        layer.track_running_stats = state.track_running_stats
        layer.running_mean = state.running_mean
        layer.running_var = state.running_var
        layer.num_batches_tracked = state.num_batches_tracked
        layer._thermaltta_restore_state = None

    def diagnostics(self) -> dict[str, int]:
        return {
            "singleton_bn_fallback_events": self.singleton_fallback_events,
            "singleton_bn_fallback_layers": len(self.singleton_fallback_layers),
        }

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
