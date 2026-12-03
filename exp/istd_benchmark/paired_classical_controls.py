from __future__ import annotations

import numpy as np

from scipy.linalg import cho_factor, cho_solve

from thermaltta.components.regularized_feature_evidence import RegularizedFeatureEvidence

def inverse_action(x,ridge,rhs):
    cf=cho_factor(x@x.T+ridge*np.eye(len(x)),lower=True)
    return (rhs-x.T@cho_solve(cf,x@rhs))/ridge

def oas_parameters(centered):
    n,d=centered.shape;gram=centered@centered.T/n
    trace=float(np.trace(gram));mu=trace/d;alpha=float(np.sum(gram*gram))/d**2
    den=(n+1)*(alpha-mu**2/d)
    shrink=1. if den<=0 else min((alpha+mu**2)/den,1.)
    return shrink,max(shrink*mu,1e-8)

class ClassicalSuite:
    def __init__(self,memory=128):
        self.encoder=RegularizedFeatureEvidence();self.memory=memory;self.data=None;self.updates=0
        self.models={};self.meta={}

    def update(self,p,b):
        if not len(p):return
        batch=np.stack([self.encoder.features(v) for v in (p,b)])
        self.data=batch if self.data is None else np.concatenate([self.data,batch],axis=1)
        self.data=self.data[:,-self.memory:];p,b=self.data;n=len(b)
        self.scale=np.sqrt((n*b.var(0)+1)/(n+1));p,b=p/self.scale,b/self.scale
        self.center=b.mean(0);d=(p-b).mean(0);gc=b-self.center;pc=p-p.mean(0)
        specs={
            'amf_b1':(gc/np.sqrt(n),30.),'amf_b2':(gc*np.sqrt(2/n),30.),
            'amf_r3':(gc/np.sqrt(n),3.),'amf_r300':(gc/np.sqrt(n),300.),
            'lda':(np.r_[gc,pc]/np.sqrt(2*n),30.)}
        shrink,reg=oas_parameters(gc);specs['amf_oas']=(gc*np.sqrt((1-shrink)/n),reg)
        self.meta={'oas_shrinkage':shrink,'oas_diagonal':reg,'n':n}
        for name,(x,ridge) in specs.items():
            v=inverse_action(x,ridge,d);t=float(d@v)
            self.models[name]=(v,max(t,1e-15))
        self.models['mean_template']=(d,max(float(d@d),1e-15))
        for name,x in [('cem',b/np.sqrt(n)),('cem_pooled',np.r_[p,b]/np.sqrt(2*n))]:
            signature=p.mean(0);v=inverse_action(x,30.,signature)
            w=v/max(float(signature@v),1e-15)
            self.models[name]=(w,float(self.center@w))
        self.updates+=1

    def score(self,q):
        z=self.encoder.features(q)/self.scale;out={}
        for name,(v,t) in self.models.items():
            if name.startswith('cem'):
                out[name]=z@v-.5
                out[name+'_midpoint']=z@v-.5*(1+t)
            else:
                # Unit response at the generated-class mean; 0 is the common
                # generated midpoint, not a claimed CFAR threshold.
                response=(z-self.center)@v
                out[name]=response/t-.5
                if name=='amf_b1':
                    # Actual unsigned AMF power with an explicit generated
                    # half-amplitude threshold. No CFAR guarantee claimed.
                    out['amf_power']=response**2/t-.25*t
        return out
