from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import torch

from exp import model_zoo

from exp.tta_methods import collect_prediction_head

from exp.istd_benchmark.confirm_four_dimensional_main24 import observations

from exp.istd_benchmark.infmae_schedule_shift import image_object_candidates

from exp.istd_benchmark.check_reference_density_readout import readout

from thermaltta.components.frozen_dual_bn import FrozenDualBN

from thermaltta.components.paired_response_evidence import PairedResponseEvidence

@dataclass
class PRLPrediction:
    mask: np.ndarray
    labels: np.ndarray
    ids: np.ndarray
    acceptance_scores: np.ndarray
    source_logits: np.ndarray
    frame_logits: np.ndarray
    generated_pairs: int
    cold: bool

class OptimizedPRLStream:
    """Reuse detector hooks; avoid per-frame BN buffer cloning and restoration.

    channels_last is opt-in and requires separate accuracy/latency validation for
    the checkpoint and GPU. CPU score auditing is also optional; GPU validation
    is the default. This class owns hooks, not the supplied networks. Do not use
    or move those networks concurrently; close the stream when finished.
    """

    def __init__(self, detector, encoder, kind, normalization, *,
                 channels_last=False, audit_device="model", bn_strategy="batch", memory=128,
                 ridge=30., background_weight=2., readout_fraction=.5, capture_observations=False):
        for network in (detector, encoder):
            if any(m.training for m in network.modules()):
                raise ValueError("Networks must be in evaluation mode")
            if any(p.requires_grad for p in network.parameters()):
                raise ValueError("Networks must have frozen parameters")
        self.device = next(detector.parameters()).device
        if next(encoder.parameters()).device != self.device:
            raise ValueError("Detector and encoder must use the same device")
        self.layout = torch.channels_last if channels_last else torch.contiguous_format
        detector.to(memory_format=self.layout)
        _, head = collect_prediction_head(detector)
        self.predictor = FrozenDualBN(detector, head, audit_device=audit_device,
                                      bn_strategy=bn_strategy)
        self.encoder = encoder
        self.kind = kind
        self.normalization = normalization
        self.learner = PairedResponseEvidence(
            memory=memory, ridge=ridge, background_weight=background_weight,
            readout_fraction=readout_fraction)
        self.capture_observations = capture_observations
        self.last_observations = None
        self.frame_index = 0
        self.closed = False

    def reset(self):
        if self.closed:
            raise RuntimeError("Stream is closed")
        self.learner.reset()
        self.frame_index = 0

    @torch.no_grad()
    def step(self, raw):
        if self.closed:
            raise RuntimeError("Stream is closed")
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim != 2 or not np.isfinite(raw).all():
            raise ValueError("Expected a finite 2D infrared image")
        x = model_zoo.prep_input(raw, self.kind, self.normalization, 0)[None]
        x = x.to(self.device).contiguous(memory_format=self.layout)
        source, frame = self.predictor.infer(x, raw.shape)
        source, frame = source[0, 0].numpy(), frame[0, 0].numpy()
        labels, records = image_object_candidates(source, frame)
        ids = np.asarray([r['label'] for r in records], dtype=int)
        query, positive, background, self.global_pair_count = observations(
            raw, source, frame, labels, ids, self.frame_index, self.encoder, return_global_count=True)
        if self.capture_observations:
            self.last_observations = (query, positive, background)
        self.learner.update(positive, background)
        scores = self.learner.score(query)
        cold = self.learner.updates == 0
        mask = readout(labels, ids, scores, cold, 0)
        self.frame_index += 1
        return PRLPrediction(mask, labels, ids, scores, source, frame,
                             len(positive), cold)

    def close(self):
        if not self.closed:
            self.predictor.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
