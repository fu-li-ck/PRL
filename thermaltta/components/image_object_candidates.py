from __future__ import annotations

import numpy as np

from scipy import ndimage

from scipy.special import logit

def image_object_candidates(source, current, current_threshold=.4):
    source, current = np.asarray(source), np.asarray(current)
    if (source.ndim != 2 or source.shape != current.shape or not source.size
            or not np.isfinite(source).all() or not np.isfinite(current).all()):
        raise ValueError('Aligned finite nonempty logit maps required')
    if not 0 < current_threshold < 1:
        raise ValueError('Current probability threshold must be in (0, 1)')
    labels, count = ndimage.label((source > 0) | (current > logit(current_threshold)),
                                  np.ones((3, 3), bool))
    sizes = np.bincount(labels.ravel(), minlength=count+1)
    return labels, [dict(label=i, area=int(sizes[i]), valid=True) for i in range(1,count+1)]
