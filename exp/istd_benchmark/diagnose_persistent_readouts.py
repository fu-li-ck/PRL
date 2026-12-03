from __future__ import annotations

import numpy as np

def mask_from(labels, records, probabilities):
    assert len(records) == len(probabilities)
    # Unscored/invalid-SCR candidates retain the original keep behavior.
    rejected = [r['label'] for r, p in zip(records, probabilities) if p <= .5]
    return (labels > 0) & ~np.isin(labels, rejected)
