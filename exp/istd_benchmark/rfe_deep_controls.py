from __future__ import annotations

import numpy as np

from thermaltta.components.image_only_sampling import uniform_image_sites

from exp.istd_benchmark.signal_identity_bank import interventions, patches

from exp.istd_benchmark.signal_identity_negative_controls import prepare

def generated(raw, i):
    sites=uniform_image_sites(raw.shape,np.random.default_rng(np.random.SeedSequence([111,i])))
    edited,metadata=interventions(raw,sites,np.random.default_rng(np.random.SeedSequence([1111,i])))
    base=patches(raw,sites)
    p,n,audit=prepare(dict(sites=sites,base_raw=base,compact_raw=patches(edited['compact'],sites),
                         elongated_raw=patches(edited['elongated'],sites)),metadata)
    held=patches(edited['held_shape'],sites)
    return sites,p,base,n,held,audit
