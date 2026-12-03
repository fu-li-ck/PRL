from __future__ import annotations

import numpy as np

from scipy.linalg import cho_factor, cho_solve

from .regularized_feature_evidence import RegularizedFeatureEvidence

class PairedResponseEvidence:
    def __init__(self,memory=128,ridge=30.,background_weight=1.,readout_fraction=.5):
        if memory<1 or ridge<=0 or background_weight<0 or not 0<=readout_fraction<=1:
            raise ValueError('Invalid paired regression parameters')
        self.memory=int(memory);self.ridge=float(ridge)
        self.background_weight=float(background_weight);self.readout_fraction=float(readout_fraction)
        self.encoder=RegularizedFeatureEvidence();self.history=False
        self.reset()

    def reset(self):
        self.updates=0;self.data=None;self.weight=None;self.intercept=0.
        self.whitening=None;self.stage_times={};self.fallbacks=0

    def _differences(self,p,b):
        return p-b

    def update(self,positive,background):
        if len(positive)!=len(background):raise ValueError('Unpaired observations')
        if not len(positive):return
        batch=np.stack([self.encoder.features(x) for x in (positive,background)])
        if not np.isfinite(batch).all():raise ValueError('Nonfinite observations')
        self.data=batch if self.data is None else np.concatenate([self.data,batch],axis=1)
        self.data=self.data[:,-self.memory:];p,b=self.data;n=len(b)
        self.whitening=np.sqrt((b.var(0)*n+1)/(n+1))
        p,b=p/self.whitening,b/self.whitening
        delta=self._differences(p,b);center=b.mean(0);bg=b-center;rhs=delta.mean(0)
        x=np.concatenate([delta/np.sqrt(n),np.sqrt(self.background_weight/n)*bg])
        gram=x@x.T+self.ridge*np.eye(len(x))
        w=(rhs-x.T@cho_solve(cho_factor(gram,lower=True),x@rhs))/self.ridge
        self.weight=w/self.whitening
        self.intercept=-float((center+self.readout_fraction*rhs)@w)
        self.updates+=1

    def score(self,features):
        if not len(features):return np.empty(0)
        if self.weight is None:return np.zeros(len(features))
        return self.encoder.features(features)@self.weight+self.intercept

    @property
    def state_bytes(self):
        return self.encoder.state_bytes+sum(v.nbytes for v in vars(self).values() if isinstance(v,np.ndarray))
