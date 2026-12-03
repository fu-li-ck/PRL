from __future__ import annotations

import numpy as np

from thermaltta.components.paired_response_evidence import PairedResponseEvidence

class Unpaired(PairedResponseEvidence):
    def __init__(self,seed=20261012,**kwargs):
        super().__init__(**kwargs);self.tags=None;self.seed=seed
    def update(self,p,b):
        if len(p):
            tags=np.full(len(p),self.updates,dtype=np.int64)
            self.tags=tags if self.tags is None else np.r_[self.tags,tags]
            self.tags=self.tags[-self.memory:]
        return super().update(p,b)
    def _differences(self,p,b):
        alternative=b.copy()
        for frame in np.unique(self.tags):
            ix=np.flatnonzero(self.tags==frame)
            order=np.random.default_rng(self.seed+int(frame)).permutation(len(ix))
            alternative[ix]=b[ix[order]]
        return p-alternative
