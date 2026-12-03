from __future__ import annotations

import numpy as np

def uniform_image_sites(shape, rng, maximum=16):
    """Preserve the frozen sampler's margin, spacing, and RNG consumption."""
    if len(shape) != 2 or any(s < 0 for s in shape) or maximum < 1:
        raise ValueError('Expected a two-dimensional shape and a positive budget')
    eligible = np.ones(shape, bool)
    eligible[:17] = False
    eligible[-17:] = False
    eligible[:, :17] = False
    eligible[:, -17:] = False
    coords = np.argwhere(eligible)
    chosen = []
    for y, x in coords[rng.permutation(len(coords))]:
        if all(max(abs(y - a), abs(x - b)) >= 34 for a, b in chosen):
            chosen.append((int(y), int(x)))
        if len(chosen) >= maximum:
            break
    return np.asarray(chosen, int).reshape(-1, 2)
