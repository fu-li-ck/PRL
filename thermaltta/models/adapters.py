from __future__ import annotations

import math

from typing import Any, Callable, Literal

import torch

import torch.nn as nn

from thermaltta.components.scores import PredictionHeadTap, probability_to_logit, validate_score_probability

from thermaltta.components.parameters import state_fingerprint

from thermaltta.contracts import DetectorOutput

OutputTransform = Callable[[Any], DetectorOutput]

InputTransform = Callable[[torch.Tensor], torch.Tensor]

class ModuleDetectorAdapter:
    """Adapt a torch module without introducing a second model forward.

    ``output_kind='logit'`` is the safest default.  Probability-output models
    must either remain unsaturated or provide ``prediction_head`` so the raw
    score is captured during the same forward.
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        output_kind: Literal["logit", "probability"] = "logit",
        input_transform: InputTransform | None = None,
        output_transform: OutputTransform | None = None,
        prediction_head: nn.Module | None = None,
        deployment_probability_threshold: float = 0.5,
        threshold_comparison: Literal["gt", "ge"] = "gt",
        score_dtype: torch.dtype | None = None,
    ) -> None:
        self.module = module
        self.source_fingerprint = state_fingerprint(module.state_dict())
        self.output_kind = output_kind
        if score_dtype not in {None, torch.float32, torch.float64}:
            raise ValueError('score_dtype must be None, torch.float32 or torch.float64')
        self.score_dtype = score_dtype
        if output_kind not in {"logit", "probability"}:
            raise ValueError(f"unknown output kind {output_kind!r}")
        self.input_transform = input_transform
        self.output_transform = output_transform
        self.deployment_probability_threshold = float(
            deployment_probability_threshold
        )
        if not 0.0 < self.deployment_probability_threshold < 1.0:
            raise ValueError("deployment_probability_threshold must lie in (0, 1)")
        if threshold_comparison not in {"gt", "ge"}:
            raise ValueError("threshold_comparison must be 'gt' or 'ge'")
        self.threshold_comparison = threshold_comparison
        self.deployment_score_threshold = (
            math.log(self.deployment_probability_threshold)
            - math.log1p(-self.deployment_probability_threshold)
        )
        if output_transform is not None and prediction_head is not None:
            raise ValueError(
                "output_transform and prediction_head are mutually exclusive"
            )
        self.forward_count = 0
        self._head_tap = (
            None if prediction_head is None else PredictionHeadTap(prediction_head)
        )

    def infer(self, image: torch.Tensor) -> DetectorOutput:
        if self._head_tap is not None:
            self._head_tap.clear()
        prepared = image if self.input_transform is None else self.input_transform(image)
        raw = self.module(prepared)
        self.forward_count += 1
        if self.output_transform is not None:
            output = self.output_transform(raw)
            if not isinstance(output, DetectorOutput):
                raise TypeError("output_transform must return DetectorOutput")
        elif self.output_kind == "logit":
            if not isinstance(raw, torch.Tensor):
                raise TypeError("logit detector must return a tensor")
            output = DetectorOutput(
                probability=torch.sigmoid(raw),
                score=raw if self.score_dtype is None else raw.to(self.score_dtype),
                probability_threshold=self.deployment_probability_threshold,
                score_threshold=self.deployment_score_threshold,
                score_space="logit",
                threshold_comparison=self.threshold_comparison,
            )
        elif self.output_kind == "probability":
            if not isinstance(raw, torch.Tensor):
                raise TypeError("probability detector must return a tensor")
            if self._head_tap is None:
                score = probability_to_logit(raw)
            else:
                score = self._head_tap.take(size=tuple(raw.shape[-2:]), dtype=self.score_dtype)
            output = DetectorOutput(
                probability=raw,
                score=score,
                probability_threshold=self.deployment_probability_threshold,
                score_threshold=self.deployment_score_threshold,
                score_space="logit",
                threshold_comparison=self.threshold_comparison,
            )
        else:
            raise ValueError(f"unknown output kind {self.output_kind!r}")
        if abs(
            float(output.probability_threshold)
            - self.deployment_probability_threshold
        ) > 1e-12:
            raise ValueError(
                "output_transform deployment threshold disagrees with adapter"
            )
        if output.threshold_comparison != self.threshold_comparison:
            raise ValueError(
                "output_transform threshold comparison disagrees with adapter"
            )
        validate_score_probability(
            output.probability,
            output.score,
            probability_threshold=output.probability_threshold,
            score_threshold=output.score_threshold,
            require_logit_equivalence=output.score_space == "logit",
            threshold_comparison=output.threshold_comparison,
        )
        return output

    def close(self) -> None:
        if self._head_tap is not None:
            self._head_tap.close()
            self._head_tap = None
