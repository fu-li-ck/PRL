from __future__ import annotations

import torch

from torch.nn import functional as F

from thermaltta.contracts import DetectorOutput

from thermaltta.components.scores import PredictionHeadTap

from thermaltta.models.adapters import ModuleDetectorAdapter

class NativeBilinearHeadAdapter(ModuleDetectorAdapter):
    def __init__(self, module, *, prediction_head, output_kind='probability', score_dtype=torch.float64):
        if output_kind != 'probability' or score_dtype != torch.float64:
            raise ValueError('Native probability and canonical FP64 logit required')
        self.native_tap = PredictionHeadTap(prediction_head)
        self.precision_checks = []
        try:
            super().__init__(module, output_kind='probability', output_transform=self._convert,
                             score_dtype=score_dtype)
        except Exception:
            self.native_tap.close()
            raise

    def _convert(self, probability):
        head = self.native_tap.take()
        if probability.ndim != 4 or probability.shape[:2] != head.shape[:2]:
            raise ValueError('Unaligned native head/probability')
        size = tuple(probability.shape[-2:])
        native = head if head.shape[-2:] == size else F.interpolate(
            head, size=size, mode='bilinear', align_corners=False)
        # Do not relax an error tolerance or silently accept a wrong head.
        if not torch.equal(native.sigmoid(), probability):
            raise ValueError('Head does not exactly reconstruct native sigmoid/bilinear graph')
        score = head.double()
        if score.shape[-2:] != size:
            score = F.interpolate(score, size=size, mode='bilinear', align_corners=False)
        canonical_probability = score.sigmoid()
        self.precision_checks.append(dict(
            native_probability_exact=True,
            native_canonical_probability_max_error=float((canonical_probability-probability.double()).abs().max()),
            native_head_hw=list(head.shape[-2:]), output_hw=list(size)))
        return DetectorOutput(probability=canonical_probability, score=score,
            probability_threshold=.5, score_threshold=0., score_space='logit', threshold_comparison='gt')

    def infer(self, image):
        self.native_tap.clear()
        return super().infer(image)

    def close(self):
        self.native_tap.close()
        super().close()
