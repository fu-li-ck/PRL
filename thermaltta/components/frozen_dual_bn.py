from __future__ import annotations

from contextlib import contextmanager

import torch

from torch import nn

from torch.nn import functional as F

from thermaltta.components.scores import PredictionHeadTap

def _validate_frozen_output(probability, score, atol=2e-6):
    """Default logit audit with one device-to-host synchronization.

    Match validate_score_probability's default acceptance conditions. The
    generic function additionally returns rounding/saturation diagnostics;
    inference does not consume those counters, so avoid computing them here.
    The raw score remains canonical at probability-rounding boundaries.
    """
    if probability.shape != score.shape or probability.numel() == 0:
        raise ValueError("Expected matching, nonempty score/probability shapes")
    if probability.device != score.device:
        raise ValueError("Score and probability must use the same device")
    if not probability.is_floating_point() or not score.is_floating_point():
        raise ValueError("Score and probability must be floating-point tensors")
    finite = torch.isfinite(probability).all() & torch.isfinite(score).all()
    in_range = ((probability >= 0) & (probability <= 1)).all()
    reconstructed = score.to(torch.float64).sigmoid()
    if probability.dtype in {torch.float16, torch.bfloat16}:
        reconstructed = reconstructed.to(probability.dtype).to(torch.float64)
    error = (reconstructed - probability.to(torch.float64)).abs().max()
    finite, in_range, error = torch.stack((finite, in_range, error)).cpu().tolist()
    if not finite:
        raise ValueError("Score and probability must be finite")
    if not in_range:
        raise ValueError("Probability must lie in [0, 1]")
    if error > atol:
        raise ValueError(f"Score is not the declared logit: error={error:.3e}")

class FrozenFrameBN:
    def __init__(self, model, *, strategy="batch"):
        if strategy not in {"batch", "scratch"}:
            raise ValueError("BN strategy must be batch or scratch")
        self.strategy = strategy
        if any(m.training for m in model.modules()):
            raise ValueError('Expected an evaluation-mode model')
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError('Expected frozen parameters')
        self.layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        if not self.layers:
            raise ValueError('Expected BatchNorm2d layers')
        if any(m.running_mean is None or m.running_var is None for m in self.layers):
            raise ValueError('Source BN buffers are required')
        self.source = {m: (m.running_mean, m.running_var, m.num_batches_tracked)
                       for m in self.layers}
        # Preserve the legacy training-BN kernel, which may differ numerically
        # when running buffers are None. Writes go only to reusable scratch.
        self.scratch = ({m: tuple(None if b is None else b.detach().clone()
                                 for b in self.source[m]) for m in self.layers}
                        if strategy == "scratch" else {})
        self.active = False
        self.closed = False
        self.singleton_fallback_events = 0
        self.handles = [m.register_forward_pre_hook(self._before) for m in self.layers]

    def _before(self, layer, inputs):
        if self.active:
            singleton = inputs[0].numel() // inputs[0].shape[1] <= 1
            # Select per-call behavior, including reuse of a BN module at
            # both singleton and nonsingleton resolutions in one forward.
            layer.training = not singleton
            if self.strategy == "scratch":
                layer.track_running_stats = True
                buffers = self.source[layer] if singleton else self.scratch[layer]
                layer.running_mean, layer.running_var, layer.num_batches_tracked = buffers
            else:
                # Batch statistics determine the output; no running updates are
                # consumed. Singleton calls fall back to frozen source stats.
                layer.track_running_stats = singleton
            self.singleton_fallback_events += int(singleton)

    @contextmanager
    def frame(self):
        if self.closed or self.active:
            raise RuntimeError('Closed or nested frame-BN context')
        saved = [(m.training, m.track_running_stats) for m in self.layers]
        self.active = True
        try:
            yield
        finally:
            self.active = False
            for m, (training, tracking) in zip(self.layers, saved):
                m.training, m.track_running_stats = training, tracking
                if self.strategy == "scratch":
                    m.running_mean, m.running_var, m.num_batches_tracked = self.source[m]

    def close(self):
        if self.active:
            raise RuntimeError('Cannot close an active frame-BN context')
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.closed = True

class FrozenDualBN:
    """Native float32 inference with complete score/probability validation.

    Optional CPU validation preserves the tolerance and rejects incorrect head
    mappings. It is performed on the entire output before optional cropping.
    No logits are reconstructed from saturated probabilities.
    """
    def __init__(self, model, prediction_head, *, audit_device="model", bn_strategy="batch"):
        if audit_device not in {"model", "cpu"}:
            raise ValueError("audit_device must be model or cpu")
        self.audit_device = audit_device
        self.model = model
        self.bn = FrozenFrameBN(model, strategy=bn_strategy)
        self.tap = PredictionHeadTap(prediction_head)
        self.forward_count = 0
        self.closed = False

    def _pass(self, image):
        self.tap.clear()
        try:
            probability = self.model(image)
            self.forward_count += 1
            if not isinstance(probability, torch.Tensor):
                raise TypeError('Expected a probability tensor')
            if len(self.tap.outputs) != 1:
                raise RuntimeError('Expected exactly one prediction-head output')
            score = self.tap.outputs.pop()
            if score.shape[-2:] != probability.shape[-2:]:
                score = F.interpolate(score, size=probability.shape[-2:],
                                      mode='bilinear', align_corners=False)
            if self.audit_device == "cpu":
                score, probability = score.detach().cpu(), probability.detach().cpu()
            score = score.to(torch.float64)
            _validate_frozen_output(probability, score)
            return score.detach().cpu()
        finally:
            self.tap.clear()

    @torch.no_grad()
    def infer(self, image, shape=None):
        if self.closed:
            raise RuntimeError('Predictor is closed')
        source = self._pass(image)
        with self.bn.frame():
            frame = self._pass(image)
        if shape is not None:
            h, w = shape
            source, frame = source[..., :h, :w], frame[..., :h, :w]
        return source, frame

    def close(self):
        self.bn.close()
        self.tap.close()
        self.closed = True
