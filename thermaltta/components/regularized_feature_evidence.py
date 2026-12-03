from __future__ import annotations

import numpy as np

import torch

from torch.nn import functional as F

class RegularizedFeatureEvidence:
    def __init__(self,specificity=.5,horizon=None,channels=256,sites=9):
        if not 0<=specificity<=1:raise ValueError('specificity must be in [0,1]')
        if horizon is not None and horizon<1:raise ValueError('horizon must be >=1')
        self.specificity=float(specificity);self.channels=channels;self.sites=sites
        self.dimension=channels*sites;self.retention=1. if horizon is None else 1-1/horizon
        self.reset()

    def reset(self):
        self.updates=0;self.mass=0.
        self.first=np.zeros((2,self.dimension),np.float64)
        self.second=np.zeros_like(self.first)
        self.means=np.zeros_like(self.first);self.variance=np.ones_like(self.first)
        self.logdet=np.zeros(2,np.float64)

    def features(self,x):
        t=torch.as_tensor(np.asarray(x),dtype=torch.float32)
        if t.ndim!=2 or t.shape[1]!=self.dimension:raise ValueError('Incorrect frozen feature shape')
        if not torch.isfinite(t).all():raise ValueError('Nonfinite frozen feature')
        t=t.reshape(-1,self.channels,self.sites)
        t=(t-t.mean(-1,keepdim=True)).flatten(1)
        return F.layer_norm(t,(self.dimension,)).double().numpy()

    def update(self,positive,background,extended):
        if len({len(x) for x in (positive,background,extended)})!=1:raise ValueError('Unaligned generated triplets')
        if not len(positive):return None
        p,b,e=[self.features(x) for x in (positive,background,extended)]
        first=np.stack([p.mean(0),.5*(b.mean(0)+e.mean(0))])
        second=np.stack([(p*p).mean(0),.5*((b*b).mean(0)+(e*e).mean(0))])
        self.mass=self.retention*self.mass+1
        self.first=self.retention*self.first+first
        self.second=self.retention*self.second+second
        # A fixed unit pseudo-observation regularizes both working classes.
        self.means=self.first/(self.mass+1)
        raw=np.maximum((self.second+1)/(self.mass+1)-self.means**2,1e-6)
        shared=raw.mean(0)
        self.variance=(1-self.specificity)*shared+self.specificity*raw
        self.logdet=np.log(self.variance).sum(1);self.updates+=1
        return dict(updates=self.updates,observation_mass=self.mass)

    def score(self,x):
        if not len(x):return np.empty(0,np.float64)
        if not self.updates:return np.zeros(len(x),np.float64)
        f=self.features(x)
        q=np.stack([np.sum((f-m)**2/v,axis=1) for m,v in zip(self.means,self.variance)],axis=1)
        logp=-.5*(q+self.logdet[None])
        return (logp[:,0]-logp[:,1])/self.dimension

    @property
    def state_bytes(self):
        return sum(x.nbytes for x in (self.first,self.second,self.means,self.variance,self.logdet))
