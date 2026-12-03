from __future__ import annotations

import numpy as np

def patches(raw, centers, radius=16):
    pad=np.pad(np.asarray(raw,np.float32),radius,mode='reflect')
    return np.asarray([pad[y:y+2*radius+1,x:x+2*radius+1] for y,x in centers],np.float32).reshape(-1,2*radius+1,2*radius+1)

def interventions(raw, centers, rng):
    output={k:np.asarray(raw,np.float32).copy() for k in ('compact','elongated','held_shape')}
    meta=[]; yy,xx=np.mgrid[-16:17,-16:17]
    for cy,cx in centers:
        patch=raw[cy-16:cy+17,cx-16:cx+17].astype(float)
        scale=max(float(patch.std()),1.);amp=float(rng.uniform(1.,6.)*scale)
        sigma=float(rng.uniform(.8,2.5));angle=float(rng.uniform(0,np.pi))
        dy,dx=yy-rng.uniform(-.5,.5),xx-rng.uniform(-.5,.5)
        a,b=np.cos(angle)*dy+np.sin(angle)*dx,-np.sin(angle)*dy+np.cos(angle)*dx
        compact=np.exp(-.5*(a*a+b*b)/sigma**2)
        elongated=np.exp(-.5*((a/(3*sigma))**2+(b/sigma)**2))
        held=np.exp(-np.sqrt(a*a+b*b)/sigma)
        fields={'compact':compact,'elongated':elongated,'held_shape':held}
        diag={}
        for kind,field in fields.items():
            field=field*np.linalg.norm(compact)/max(np.linalg.norm(field),1e-12)
            edited=np.clip(patch+amp*field,0,255).astype(np.float32)
            output[kind][cy-16:cy+17,cx-16:cx+17]=edited
            diag[kind]=dict(delta_l2=float(np.linalg.norm(edited-patch)),saturated=float((edited>=255).mean()))
        meta.append(dict(y=int(cy),x=int(cx),sigma=sigma,amplitude=amp,scale=scale,details=diag))
    return output,meta
