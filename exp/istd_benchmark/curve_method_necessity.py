from __future__ import annotations

import numpy as np

from exp.istd_benchmark.metric_protocol import evaluate_binary_prediction

def counts(mask, target):
    c = evaluate_binary_prediction(mask.astype(np.float32), target)
    return np.array([c.tp, c.fp_components, c.fn, c.fp_area, c.total_area, c.images], dtype=np.int64)
