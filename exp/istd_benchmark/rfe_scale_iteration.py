from __future__ import annotations

import numpy as np

from exp.istd_benchmark.rfe_deep_controls import generated

SCALES=(1.4142135623730951,1.7320508075688772,2.0)

def scale_patches(raw,i):
    sites,p,b,n,_,_=generated(raw,i)
    rng=np.random.default_rng(np.random.SeedSequence([1111,i]))
    yy,xx=np.mgrid[-16:17,-16:17]
    result=[];audit=[]
    for j,site in enumerate(sites):
        rng.uniform(1,6);sigma=rng.uniform(.8,2.5);rng.uniform(0,np.pi)
        dy,dx=yy-rng.uniform(-.5,.5),xx-rng.uniform(-.5,.5)
        delta=np.maximum(p[j].astype(float)-b[j],0)
        energy=np.linalg.norm(delta)
        fields=[delta,np.maximum(n['short_energy'][j].astype(float)-b[j],0)]
        for scale in SCALES:
            f=np.exp(-.5*(dy*dy+dx*dx)/(sigma*scale)**2)
            fields.append(f*energy/max(np.linalg.norm(f),1e-12))
        fields=np.stack(fields)
        largest=fields.max(0);active=largest>1e-8
        gain=min(1.,float(np.min((255.-b[j][active])/largest[active]))) if active.any() else 1.
        gain=max(gain,0.)
        result.append((b[j]+gain*fields).astype(np.float32))
        audit.append(dict(gain=gain,energy=energy,sigma=float(sigma),
                          energies=np.linalg.norm(gain*fields,axis=(1,2)).tolist()))
    values=np.stack(result,axis=1) if result else np.empty((5,0,33,33),np.float32)
    return sites,values,b,audit
