from __future__ import annotations

import hashlib

import copy

from dataclasses import dataclass, fields, is_dataclass

from typing import Any, Mapping

import torch

import torch.nn as nn

def state_fingerprint(value: Any) -> str:
    """Hash nested tensor/config state without pickle or device dependence."""
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor\0")
            digest.update(str(tensor.dtype).encode())
            digest.update(repr(tuple(tensor.shape)).encode())
            digest.update(
                tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            )
        elif is_dataclass(item) and not isinstance(item, type):
            digest.update(f"dataclass:{type(item).__qualname__}\0".encode())
            for field_info in fields(item):
                digest.update(field_info.name.encode())
                update(getattr(item, field_info.name))
        elif isinstance(item, Mapping):
            digest.update(b"mapping\0")
            for key in sorted(item, key=lambda current: repr(current)):
                update(key)
                update(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(f"sequence:{type(item).__name__}\0".encode())
            for child in item:
                update(child)
        elif isinstance(item, (str, int, float, bool)) or item is None:
            digest.update(f"scalar:{type(item).__name__}:{item!r}\0".encode())
        else:
            raise TypeError(
                f"unsupported state value for fingerprint: {type(item)!r}"
            )
        # Delimit every node, including containers: [[1], 2] and [[1, 2]]
        # must not have identical serialized token streams.
        digest.update(b"\0end\0")

    update(value)
    return digest.hexdigest()

def clone_state_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return type(value)(
            (key, clone_state_to_cpu(item)) for key, item in value.items()
        )
    if isinstance(value, tuple):
        return tuple(clone_state_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [clone_state_to_cpu(item) for item in value]
    return copy.deepcopy(value)

@dataclass(frozen=True)
class ParameterSnapshot:
    module_state: Mapping[str, Any]
    optimizer_state: Mapping[str, Any] | None = None
    schema_version: int = 1

    @classmethod
    def capture(
        cls, module: nn.Module, optimizer: torch.optim.Optimizer | None = None,
    ) -> "ParameterSnapshot":
        return cls(
            module_state=clone_state_to_cpu(module.state_dict()),
            optimizer_state=(
                None if optimizer is None
                else clone_state_to_cpu(optimizer.state_dict())
            ),
        )

    def restore(
        self, module: nn.Module, optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        if self.schema_version != 1:
            raise ValueError(
                f"unsupported parameter snapshot schema {self.schema_version}"
            )
        if self.optimizer_state is not None and optimizer is None:
            raise ValueError("snapshot contains optimizer state but none was provided")
        module.load_state_dict(self.module_state, strict=True)
        if self.optimizer_state is not None:
            # Optimizer.load_state_dict can reuse same-device tensors.  Never
            # let future momentum updates write into a checkpoint/reset anchor.
            optimizer.load_state_dict(copy.deepcopy(self.optimizer_state))
