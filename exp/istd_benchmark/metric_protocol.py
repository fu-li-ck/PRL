from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scipy import optimize

from skimage import measure

@dataclass(frozen=True)
class MetricCounts:
    tp: int
    fp_components: int
    fn: int
    fp_area: int
    total_area: int
    matched_iou_sum: float
    images: int = 1

    @property
    def pd(self) -> float:
        denom = self.tp + self.fn
        return float(self.tp / denom) if denom else 0.0

    @property
    def loc_iou(self) -> float:
        denom = self.tp + self.fp_components + self.fn
        return float(self.tp / denom) if denom else 0.0

    @property
    def seg_iou(self) -> float:
        return float(self.matched_iou_sum / self.tp) if self.tp else 0.0

    @property
    def hiou(self) -> float:
        return float(self.seg_iou * self.loc_iou)

    @property
    def false_alarm(self) -> float:
        return float(self.fp_area / self.total_area) if self.total_area else 0.0

    @property
    def false_targets_per_image(self) -> float:
        return float(self.fp_components / self.images) if self.images else 0.0

    def as_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp_components": self.fp_components,
            "fn": self.fn,
            "fp_area": self.fp_area,
            "total_area": self.total_area,
            "pd": self.pd,
            "loc_iou": self.loc_iou,
            "seg_iou": self.seg_iou,
            "hiou": self.hiou,
            "false_alarm": self.false_alarm,
            "false_targets_per_image": self.false_targets_per_image,
        }

def _component_iou(gt_map, pred_map, gt_prop, pred_prop) -> float:
    r1 = max(gt_prop.bbox[0], pred_prop.bbox[0])
    c1 = max(gt_prop.bbox[1], pred_prop.bbox[1])
    r2 = min(gt_prop.bbox[2], pred_prop.bbox[2])
    c2 = min(gt_prop.bbox[3], pred_prop.bbox[3])
    if r1 >= r2 or c1 >= c2:
        return 0.0

    gt = gt_map[r1:r2, c1:c2] == gt_prop.label
    pred = pred_map[r1:r2, c1:c2] == pred_prop.label
    inter = int(np.count_nonzero(gt & pred))
    if inter == 0:
        return 0.0
    union = int(gt_prop.area + pred_prop.area - inter)
    return float(inter / union) if union else 0.0

def _match_components(gt_map, pred_map, gt_props, pred_props, overlap_threshold=0.5, distance_threshold=3):
    if not gt_props or not pred_props:
        return []

    distances = np.zeros((len(gt_props), len(pred_props)), dtype=np.float64)
    ious = np.zeros_like(distances)
    for i, gt_prop in enumerate(gt_props):
        gt_centroid = np.asarray(gt_prop.centroid, dtype=np.float64)
        for j, pred_prop in enumerate(pred_props):
            pred_centroid = np.asarray(pred_prop.centroid, dtype=np.float64)
            distances[i, j] = float(np.linalg.norm(gt_centroid - pred_centroid))
            ious[i, j] = _component_iou(gt_map, pred_map, gt_prop, pred_prop)

    matches = []
    valid_iou = ious >= overlap_threshold
    if valid_iou.any():
        invalid_cost = distances.max() + gt_map.size + 1.0
        cost = np.where(valid_iou, distances, invalid_cost)
        rows, cols = optimize.linear_sum_assignment(cost)
        for row, col in zip(rows, cols):
            if valid_iou[row, col]:
                matches.append((int(row), int(col), float(ious[row, col])))

    used_gt = {m[0] for m in matches}
    used_pred = {m[1] for m in matches}
    free_gt = [i for i in range(len(gt_props)) if i not in used_gt]
    free_pred = [j for j in range(len(pred_props)) if j not in used_pred]
    if free_gt and free_pred:
        sub = distances[np.ix_(free_gt, free_pred)]
        rows, cols = optimize.linear_sum_assignment(sub)
        for row, col in zip(rows, cols):
            gt_idx = free_gt[int(row)]
            pred_idx = free_pred[int(col)]
            if distances[gt_idx, pred_idx] < distance_threshold:
                matches.append((gt_idx, pred_idx, float(ious[gt_idx, pred_idx])))
    return matches

def evaluate_binary_prediction(prob: np.ndarray, mask: np.ndarray, threshold: float = 0.5) -> MetricCounts:
    prob = np.asarray(prob, dtype=np.float32)
    mask = np.asarray(mask).astype(bool)
    if prob.shape != mask.shape:
        raise ValueError(f"shape mismatch: prob={prob.shape}, mask={mask.shape}")
    if prob.min() < 0 or prob.max() > 1:
        raise ValueError("prob must be normalized to [0, 1]")

    gt_map = measure.label(mask, connectivity=2)
    pred_map = measure.label(prob > threshold, connectivity=2)
    gt_props = measure.regionprops(gt_map)
    pred_props = measure.regionprops(pred_map)
    matches = _match_components(gt_map, pred_map, gt_props, pred_props)
    matched_gt = {m[0] for m in matches}
    matched_pred = {m[1] for m in matches}
    fp_area = int(sum(prop.area for idx, prop in enumerate(pred_props) if idx not in matched_pred))
    return MetricCounts(
        tp=len(matches),
        fp_components=len(pred_props) - len(matched_pred),
        fn=len(gt_props) - len(matched_gt),
        fp_area=fp_area,
        total_area=int(mask.size),
        matched_iou_sum=float(sum(m[2] for m in matches)),
        images=1,
    )
