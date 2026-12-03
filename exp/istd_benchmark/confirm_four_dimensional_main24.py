from __future__ import annotations

import numpy as np

from thermaltta.components.infmae_local_features import local68, encode_local

from exp.istd_benchmark.signal_identity_geometry import geometries

from exp.istd_benchmark.rfe_scale_iteration import scale_patches

from exp.istd_benchmark.rfe_candidate_context_exploration import context_sites, independent_images

def observations(raw, s, c, labels, ids, i, encoder, return_global_count=False):
    centers, _, _ = geometries(labels, ids, np.maximum(s, c))
    sites, values, background, _ = scale_patches(raw, i)
    cut = max(0, len(sites) - max(1, len(sites)//4))
    images = [local68(raw, site, value) for site, value in zip(sites[:cut], values[0, :cut])]
    images += [local68(raw, site, value) for site, value in zip(sites[:cut], background[:cut])]
    encoded = encode_local(encoder, images).reshape(2, cut, 2304)
    locations = context_sites(s, c, labels, maximum=cut)
    # Preserve the exact independent local intervention path used in development.
    context = (encode_local(encoder, independent_images(raw, locations, i)).reshape(3, len(locations), 2304)
               if len(locations) else np.empty((3, 0, 2304), np.float32))
    query = encode_local(encoder, [local68(raw, center) for center in centers])
    result = query, np.r_[encoded[0], context[0]], np.r_[encoded[1], context[1]]
    return (*result, cut) if return_global_count else result
