from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from exp.istd_benchmark.metric_protocol import MetricCounts, evaluate_binary_prediction

@dataclass
class ThresholdAccumulator:
    threshold: float
    tp: int = 0
    fp_components: int = 0
    fn: int = 0
    fp_area: int = 0
    total_area: int = 0
    matched_iou_sum: float = 0.0
    images: int = 0
    intersection: int = 0
    union: int = 0
    sample_iou_sum: float = 0.0
    sample_iou_count: int = 0

    @classmethod
    def create(cls, threshold: float):
        return cls(float(threshold))

    def update(self, score: np.ndarray, mask: np.ndarray):
        prediction = np.asarray(score) > self.threshold
        target = np.asarray(mask).astype(bool)
        counts = evaluate_binary_prediction(
            prediction.astype(np.float32), target, 0.5,
        )
        self.tp += counts.tp
        self.fp_components += counts.fp_components
        self.fn += counts.fn
        self.fp_area += counts.fp_area
        self.total_area += counts.total_area
        self.matched_iou_sum += counts.matched_iou_sum
        self.images += counts.images
        intersection = int(np.count_nonzero(prediction & target))
        union = int(np.count_nonzero(prediction | target))
        self.intersection += intersection
        self.union += union
        if union:
            self.sample_iou_sum += intersection / union
            self.sample_iou_count += 1

    def summary(self) -> dict:
        counts = MetricCounts(
            tp=self.tp, fp_components=self.fp_components, fn=self.fn,
            fp_area=self.fp_area, total_area=self.total_area,
            matched_iou_sum=self.matched_iou_sum, images=self.images,
        )
        probability = 1.0 / (1.0 + math.exp(-self.threshold)) \
            if abs(self.threshold) < 40.0 else (1.0 if self.threshold > 0 else 0.0)
        return {
            "logit_threshold": self.threshold,
            "probability_equivalent": probability,
            "intersection": self.intersection,
            "union": self.union,
            "sample_iou_sum": self.sample_iou_sum,
            "sample_iou_count": self.sample_iou_count,
            "mIoU": self.intersection / max(self.union, 1),
            "nIoU": self.sample_iou_sum / max(self.sample_iou_count, 1),
            "hIoU": counts.hiou,
            "Pd": counts.pd,
            "FalseTargets": counts.false_targets_per_image,
            "Fa": counts.false_alarm,
            **counts.as_dict(),
        }
