from __future__ import annotations

import numpy as np

def readout(labels, ids, logits, cold, threshold):
    if not cold and (logits.shape != ids.shape or not np.isfinite(logits).all()):
        raise ValueError('Invalid saved scores')
    rejected = [] if cold else ids[logits <= threshold]
    # Components outside valid ids retain the original bypass behavior.
    return (labels > 0) & ~np.isin(labels, rejected)
