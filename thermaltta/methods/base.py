from __future__ import annotations

from abc import ABC, abstractmethod

from typing import Any, Mapping

from thermaltta.components.parameters import clone_state_to_cpu

from thermaltta.contracts import AdaptationBatch, MethodSpec, RuntimeContext, TTAOutput

from thermaltta.models.protocol import DetectorProtocol

class BaseTTAMethod(ABC):
    """Small method contract with explicit reset and serialization semantics."""

    state_schema_version = 1

    def __init__(self, detector: DetectorProtocol, spec: MethodSpec) -> None:
        self.detector = detector
        self.spec = spec
        self._initial_payload: Mapping[str, Any] | None = None
        self._context: RuntimeContext | None = None
        self._configuration_fingerprint: str | None = None

    def seal_initial_state(self) -> None:
        """Freeze the post-configuration source state used by reset events."""
        if self._initial_payload is not None:
            raise RuntimeError("initial TTA state has already been sealed")
        payload = self._capture_payload()
        declared = set(self.spec.state_scopes)
        observed = set(payload)
        if observed != declared:
            raise ValueError(
                "runtime state slots do not match MethodSpec.state_scopes: "
                f"declared={sorted(declared)}, observed={sorted(observed)}"
            )
        self._initial_payload = clone_state_to_cpu(payload)

    @abstractmethod
    def _capture_payload(self) -> Mapping[str, Any]:
        ...

    @abstractmethod
    def _load_payload(self, payload: Mapping[str, Any]) -> None:
        ...

    @abstractmethod
    def adapt_and_predict(self, batch: AdaptationBatch) -> TTAOutput:
        ...

    def runtime_state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.state_schema_version,
            "method_name": self.spec.name,
            "method_version": self.spec.version,
            "method_config_fingerprint": self._configuration_fingerprint,
            "detector_source_fingerprint": self.detector.source_fingerprint,
            "payload": clone_state_to_cpu(self._capture_payload()),
        }

    def bind_configuration(self, fingerprint: str) -> None:
        if self._configuration_fingerprint is not None:
            raise RuntimeError("method configuration identity is already bound")
        self._configuration_fingerprint = str(fingerprint)

    @property
    def configuration_fingerprint(self) -> str | None:
        return self._configuration_fingerprint

    def load_runtime_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state.get("schema_version", -1)) != self.state_schema_version:
            raise ValueError("unsupported ThermalTTA runtime state schema")
        if state.get("method_name") != self.spec.name:
            raise ValueError(
                f"runtime state is for {state.get('method_name')!r}, "
                f"not {self.spec.name!r}"
            )
        if state.get("method_version") != self.spec.version:
            raise ValueError("runtime state method version mismatch")
        if (
            state.get("method_config_fingerprint")
            != self._configuration_fingerprint
        ):
            raise ValueError("runtime state method configuration mismatch")
        if (
            state.get("detector_source_fingerprint")
            != self.detector.source_fingerprint
        ):
            raise ValueError("runtime state source detector mismatch")
        payload = state.get("payload")
        if not isinstance(payload, Mapping):
            raise TypeError("runtime state payload must be a mapping")
        self._load_payload(payload)

    def _reset_scope(self, scope: str) -> None:
        slots = {
            slot for slot, slot_scope in self.spec.state_scopes.items()
            if slot_scope == scope
        }
        if not slots:
            return
        if self._initial_payload is None:
            raise RuntimeError("method did not seal its initial state")
        payload = dict(self._capture_payload())
        for slot in slots:
            payload[slot] = clone_state_to_cpu(self._initial_payload[slot])
        self._load_payload(payload)

    def _reset_all_mutable_state(self) -> None:
        if self._initial_payload is None:
            raise RuntimeError("method did not seal its initial state")
        mutable = {
            slot for slot, scope in self.spec.state_scopes.items()
            if scope != "source_immutable"
        }
        if not mutable:
            return
        payload = dict(self._capture_payload())
        for slot in mutable:
            payload[slot] = clone_state_to_cpu(self._initial_payload[slot])
        self._load_payload(payload)

    def start_run(self, context: RuntimeContext) -> None:
        self._context = context
        self._reset_scope("run")

    def resume_run(self, context: RuntimeContext) -> None:
        """Attach a restored method state to a runtime without resetting it."""
        self._context = context

    def start_episode(self) -> None:
        """Restore all adaptive slots for a fully episodic frame."""
        self._reset_all_mutable_state()

    def start_scenario(self, _scenario_id: str) -> None:
        self._reset_scope("scenario")

    def start_stream(self, _stream_id: str) -> None:
        self._reset_scope("stream")

    def start_frame(self, _batch: AdaptationBatch) -> None:
        self._reset_scope("frame")

    def close(self) -> None:
        self.detector.close()
