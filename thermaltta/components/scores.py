from __future__ import annotations

import math

from typing import Any, Literal

import torch

import torch.nn as nn

import torch.nn.functional as F

def probability_to_logit(
    probability: torch.Tensor, *, saturation_epsilon: float | None = None,
) -> torch.Tensor:
    """Convert probabilities to float64 logits without hiding saturation.

    By default exact zeros/ones are rejected because clamping them creates an
    artificial operating-curve ceiling.  Callers may opt into clamping only
    for deployment-only diagnostics, not strict FROC evidence.
    """
    values = probability.to(dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("probability contains non-finite values")
    if (values < 0.0).any() or (values > 1.0).any():
        raise ValueError("probability must lie in [0, 1]")
    if saturation_epsilon is None:
        saturated = (values <= 0.0) | (values >= 1.0)
        if saturated.any():
            raise ValueError(
                "cannot recover an unbounded score from saturated probability; "
                "provide a raw score from the detector forward"
            )
    else:
        epsilon = float(saturation_epsilon)
        if not 0.0 < epsilon < 0.5:
            raise ValueError("saturation_epsilon must lie in (0, 0.5)")
        values = values.clamp(epsilon, 1.0 - epsilon)
    return torch.log(values) - torch.log1p(-values)

def validate_score_probability(
    probability: torch.Tensor,
    score: torch.Tensor,
    *,
    probability_threshold: float = 0.5,
    score_threshold: float = 0.0,
    require_logit_equivalence: bool = True,
    threshold_comparison: Literal["gt", "ge"] = "gt",
    atol: float = 2e-6,
) -> dict[str, Any]:
    if probability.shape != score.shape:
        raise ValueError("probability and score must have identical shapes")
    if probability.numel() == 0:
        raise ValueError("probability and score must be non-empty")
    if probability.device != score.device:
        raise ValueError("probability and score must be on the same device")
    if not probability.is_floating_point() or not score.is_floating_point():
        raise ValueError("probability and score must be floating-point tensors")
    if not torch.isfinite(probability).all() or not torch.isfinite(score).all():
        raise ValueError("probability and score must be finite")
    if (probability < 0).any() or (probability > 1).any():
        raise ValueError("probability must lie in [0, 1]")
    if not math.isfinite(float(probability_threshold)) or not (
        0.0 < float(probability_threshold) < 1.0
    ):
        raise ValueError("probability_threshold must be finite and lie in (0, 1)")
    if not math.isfinite(float(score_threshold)):
        raise ValueError("score_threshold must be finite")
    if threshold_comparison == "gt":
        probability_decision = probability > float(probability_threshold)
        score_decision = score > float(score_threshold)
    elif threshold_comparison == "ge":
        probability_decision = probability >= float(probability_threshold)
        score_decision = score >= float(score_threshold)
    else:
        raise ValueError("threshold_comparison must be 'gt' or 'ge'")
    representation_mismatch = probability_decision != score_decision
    mismatches = int(representation_mismatch.sum().item())
    maximum_probability_error = None
    rounding_mismatches = 0
    if require_logit_equivalence:
        expected_score_threshold = (
            math.log(float(probability_threshold))
            - math.log1p(-float(probability_threshold))
        )
        if not math.isclose(
            float(score_threshold), expected_score_threshold,
            rel_tol=0.0, abs_tol=1e-12,
        ):
            raise ValueError(
                "logit score_threshold is not equivalent to probability_threshold"
            )
        reconstructed = torch.sigmoid(score.to(dtype=torch.float64))
        maximum_probability_error = float(
            (reconstructed - probability.to(dtype=torch.float64)).abs().max().item()
        )
        comparison_probability = reconstructed
        if probability.dtype in {torch.float16, torch.bfloat16}:
            # Validate the representable probability, not an unattainable
            # float64 sigmoid.  Do not broadly relax tolerance for wrong scores.
            comparison_probability = reconstructed.to(probability.dtype).to(torch.float64)
        representation_error = float(
            (comparison_probability - probability.to(torch.float64)).abs().max().item()
        )
        if representation_error > atol:
            raise ValueError(
                "score is not the declared logit of probability: maximum "
                f"error={maximum_probability_error:.3e}, atol={atol:.3e}"
            )
        # The analytic logit threshold was checked above.  A second sigmoid
        # decision can round onto tau even in float64 (e.g. z=1e-20 at tau=.5).
        # The raw score remains the canonical decision, without re-rounding.
        # Stored low-precision probabilities may round exactly onto tau even
        # though their raw logits lie immediately above/below the boundary.
        rounding_mismatches = mismatches
    elif mismatches:
        raise ValueError(
            f"score/probability decision mismatch at {mismatches} pixels"
        )
    return {
        "decision_mismatch_pixels": 0,
        "probability_rounding_mismatch_pixels": rounding_mismatches,
        "canonical_decision_source": "score",
        "maximum_probability_error": maximum_probability_error,
        "probability_saturation_pixels": int(
            ((probability <= 0.0) | (probability >= 1.0)).sum().item()
        ),
    }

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
