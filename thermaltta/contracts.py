from __future__ import annotations

from dataclasses import dataclass, field

from typing import Any, Literal, Mapping, Sequence

import torch

StateScope = Literal[
    "source_immutable", "run", "scenario", "stream", "frame"
]

RuntimeMode = Literal["frame", "stream"]

UpdateScope = Literal[
    "none", "bn_stats", "bn_affine", "head", "adapter", "full"
]

@dataclass(frozen=True)
class ReferenceSpec:
    citation: str
    implementation: str
    equivalence: str
    locked_parameters: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class AdaptationSchedule:
    deployment_stage: Literal["before_update", "during_update", "after_update"]
    update_stage: Literal[
        "none", "after_deployment", "during_deployment", "before_deployment"
    ]
    deployment_model: Literal["source", "student", "teacher", "ensemble"]
    current_frame_updates_before_deployment: bool

    def __post_init__(self) -> None:
        if self.deployment_stage not in {
            "before_update", "during_update", "after_update"
        }:
            raise ValueError(f"unknown deployment stage {self.deployment_stage!r}")
        if self.update_stage not in {
            "none", "after_deployment", "during_deployment", "before_deployment"
        }:
            raise ValueError(f"unknown update stage {self.update_stage!r}")
        if self.deployment_model not in {
            "source", "student", "teacher", "ensemble"
        }:
            raise ValueError(f"unknown deployment model {self.deployment_model!r}")
        current_affects_deployment = self.update_stage in {
            "before_deployment",
            "during_deployment",
        }
        if current_affects_deployment != self.current_frame_updates_before_deployment:
            raise ValueError(
                "schedule disagreement: update_stage and "
                "current_frame_updates_before_deployment do not match"
            )
        if (
            self.update_stage == "during_deployment"
            and self.deployment_stage != "during_update"
        ):
            raise ValueError(
                "an update during deployment requires deployment_stage='during_update'"
            )
        if self.update_stage == "none" and self.deployment_stage != "before_update":
            raise ValueError("a frozen method cannot deploy after an update")

@dataclass(frozen=True)
class MethodSpec:
    name: str
    version: str
    schedule: AdaptationSchedule
    update_scope: UpdateScope
    supports_frame: bool = True
    supports_stream: bool = True
    supports_operating_curve: bool = True
    passes: int = 1
    forwards_per_frame: int | None = None
    backwards_per_frame: int | None = None
    target_labels_used: bool = False
    source_artifacts: tuple[str, ...] = ()
    state_scopes: Mapping[str, StateScope] = field(default_factory=dict)
    reference: ReferenceSpec | None = None
    reporting_name: str | None = None

    def __post_init__(self) -> None:
        if not self.name or any(character.isspace() for character in self.name):
            raise ValueError("method name must be non-empty and contain no spaces")
        if self.passes < 1:
            raise ValueError("passes must be at least one")
        if self.update_scope not in {
            "none", "bn_stats", "bn_affine", "head", "adapter", "full"
        }:
            raise ValueError(f"unknown update scope {self.update_scope!r}")
        if self.forwards_per_frame is not None and self.forwards_per_frame < 0:
            raise ValueError("forwards_per_frame must be non-negative")
        if self.backwards_per_frame is not None and self.backwards_per_frame < 0:
            raise ValueError("backwards_per_frame must be non-negative")
        if self.target_labels_used:
            raise ValueError("ThermalTTA methods must not use target labels")
        allowed = {"source_immutable", "run", "scenario", "stream", "frame"}
        invalid = set(self.state_scopes.values()) - allowed
        if invalid:
            raise ValueError(f"unknown state scopes: {sorted(invalid)}")
        if len(set(self.source_artifacts)) != len(self.source_artifacts):
            raise ValueError("source_artifacts must not contain duplicates")

_FORBIDDEN_TARGET_KEYS = {
    "annotation",
    "annotations",
    "ground_truth",
    "ground_truth_path",
    "gt",
    "gt_path",
    "label",
    "label_path",
    "labels",
    "mask",
    "mask_path",
    "masks",
    "target_label",
    "target_labels",
    "target_mask",
    "target_masks",
}

def _normalise_metadata_key(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")

def _find_forbidden_target_keys(
    value: Any, path: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Find annotation-like keys through nested mappings and containers."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        leaked: list[str] = []
        for index, item in enumerate(value):
            leaked.extend(_find_forbidden_target_keys(item, (*path, str(index))))
        return tuple(leaked)
    if not isinstance(value, Mapping):
        return ()
    leaked: list[str] = []
    for raw_key, item in value.items():
        key = _normalise_metadata_key(raw_key)
        item_path = (*path, key)
        if key in _FORBIDDEN_TARGET_KEYS:
            leaked.append(".".join(item_path))
        leaked.extend(_find_forbidden_target_keys(item, item_path))
    return tuple(leaked)

@dataclass(frozen=True)
class AdaptationBatch:
    image: torch.Tensor
    frame_id: str
    scenario_id: str
    stream_id: str | None = None
    frame_index: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Optional unlabeled, original-resolution grayscale raster. Kept separate
    # from normalized/padded network input and from all offline target masks.
    raw_image: Any | None = None

    def __post_init__(self) -> None:
        if self.image.ndim != 4:
            raise ValueError(
                f"adaptation image must be BCHW, got {tuple(self.image.shape)}"
            )
        if self.image.shape[0] != 1:
            raise ValueError(
                f"strict online adaptation requires batch size 1, got {self.image.shape[0]}"
            )
        if not self.frame_id or not self.scenario_id:
            raise ValueError("frame_id and scenario_id must be non-empty")
        leaked = _find_forbidden_target_keys(self.metadata)
        if leaked:
            raise ValueError(
                f"target annotations are forbidden in AdaptationBatch: {sorted(leaked)}"
            )
        if self.frame_index is not None and self.frame_index < 0:
            raise ValueError("frame_index must be non-negative")

@dataclass
class DetectorOutput:
    probability: torch.Tensor
    score: torch.Tensor
    probability_threshold: float = 0.5
    score_threshold: float = 0.0
    score_space: Literal["logit", "custom"] = "logit"
    threshold_comparison: Literal["gt", "ge"] = "gt"
    operating_curve_score_valid: bool = True
    aux: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.probability.shape != self.score.shape:
            raise ValueError(
                "detector probability/score shape mismatch: "
                f"{tuple(self.probability.shape)} vs {tuple(self.score.shape)}"
            )
        if self.probability.ndim != 4:
            raise ValueError("detector output must be BCHW")
        if not 0.0 < float(self.probability_threshold) < 1.0:
            raise ValueError("probability_threshold must lie in (0, 1)")
        if self.threshold_comparison not in {"gt", "ge"}:
            raise ValueError("threshold_comparison must be 'gt' or 'ge'")

@dataclass
class TTAOutput:
    probability: torch.Tensor
    score: torch.Tensor
    probability_threshold: float = 0.5
    score_threshold: float = 0.0
    score_space: Literal["logit", "custom"] = "logit"
    threshold_comparison: Literal["gt", "ge"] = "gt"
    operating_curve_score_valid: bool = True
    deployment_mask: torch.Tensor | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def resolved_deployment_mask(self) -> torch.Tensor:
        """Return the explicit final mask or derive it from the raw score."""
        if self.deployment_mask is not None:
            return self.deployment_mask.to(dtype=torch.bool)
        if self.threshold_comparison == "gt":
            return self.score > float(self.score_threshold)
        if self.threshold_comparison == "ge":
            return self.score >= float(self.score_threshold)
        raise ValueError("threshold_comparison must be 'gt' or 'ge'")

    @classmethod
    def from_detector(
        cls, output: DetectorOutput, diagnostics: Mapping[str, Any] | None = None,
    ) -> "TTAOutput":
        return cls(
            probability=output.probability,
            score=output.score,
            probability_threshold=output.probability_threshold,
            score_threshold=output.score_threshold,
            score_space=output.score_space,
            threshold_comparison=output.threshold_comparison,
            operating_curve_score_valid=output.operating_curve_score_valid,
            diagnostics={} if diagnostics is None else diagnostics,
        )

@dataclass(frozen=True)
class RuntimeContext:
    mode: RuntimeMode
    lifecycle: Literal["episodic", "continual"]
    seed: int = 17
    device: str = "cpu"
    deployment_probability_threshold: float = 0.5
    threshold_comparison: Literal["gt", "ge"] = "gt"

    def __post_init__(self) -> None:
        if self.mode not in {"frame", "stream"}:
            raise ValueError(f"unknown runtime mode {self.mode!r}")
        if not 0.0 < self.deployment_probability_threshold < 1.0:
            raise ValueError("deployment threshold must lie in (0, 1)")
        if self.threshold_comparison not in {"gt", "ge"}:
            raise ValueError("threshold_comparison must be 'gt' or 'ge'")
