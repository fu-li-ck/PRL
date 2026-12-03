from __future__ import annotations

import numpy as np

from scipy.special import erf, j1

from scipy.optimize import brentq

FAMILIES = ('gaussian','airy','finite_disk')

YY,XX=np.mgrid[-16:17,-16:17]

def centered(x):
    mass=float(x.sum())
    if mass<=1e-10:return (0.,0.)
    return float((YY*x).sum()/mass),float((XX*x).sum()/mass)

def radius50(x,center):
    radius=np.hypot(YY-center[0],XX-center[1]).ravel()
    order=np.argsort(radius,kind='stable');r=radius[order];m=x.ravel()[order]
    unique,idx=np.unique(r,return_index=True);weights=np.add.reduceat(m,idx)
    cumulative=np.cumsum(weights)
    if cumulative[-1]<=0:return 0.
    return float(np.interp(.5*cumulative[-1],np.r_[0.,cumulative],np.r_[0.,unique]))

def gaussian_integrated(scale,cy,cx):
    den=np.sqrt(2)*scale
    gy=.5*(erf((YY+.5-cy)/den)-erf((YY-.5-cy)/den))
    gx=.5*(erf((XX+.5-cx)/den)-erf((XX-.5-cx)/den))
    return gy*gx

def profile(family,scale,center):
    cy,cx=center
    if family=='airy':
        out=np.zeros((33,33),np.float64)
        # Fixed 4x4 midpoint pixel integration. Same finite support for all arms.
        for oy in (-.375,-.125,.125,.375):
            for ox in (-.375,-.125,.125,.375):
                r=np.hypot(YY+oy-cy,XX+ox-cx)/scale
                value=np.ones_like(r);valid=r>1e-10
                value[valid]=(2*j1(r[valid])/r[valid])**2
                out+=value/16
        return out
    if family=='finite_disk':
        # Uniform disk convolved with Gaussian PSF, approximated by a fixed
        # 2 radial x 8 angular equal-area quadrature, then exact pixel integration.
        out=np.zeros((33,33),np.float64)
        for rr in np.sqrt((np.arange(2)+.5)/2)*(.9*scale):
            for angle in (np.arange(8)+.5)*(2*np.pi/8):
                out+=gaussian_integrated(scale,cy+rr*np.sin(angle),cx+rr*np.cos(angle))/16
        return out
    raise ValueError(family)

def families(actual):
    actual=np.maximum(np.asarray(actual,np.float64),0.)
    total=float(actual.sum());center=centered(actual);target=radius50(actual,center)
    if total<1e-8:
        return np.zeros((3,33,33),np.float64),dict(total=total,r50=target,zero=True)
    values=[actual];scales=[];errors=[]
    for family in FAMILIES[1:]:
        fn=lambda scale: radius50(profile(family,scale,center),center)-target
        lo,hi=.08,12.
        assert fn(lo)<=0 and fn(hi)>=0,(family,target,fn(lo),fn(hi))
        scale=brentq(fn,lo,hi,xtol=2e-4,maxiter=35)
        field=profile(family,scale,center);field*=total/field.sum()
        err=abs(radius50(field,center)-target)
        assert err<.025,(family,target,err)
        values.append(field);scales.append(float(scale));errors.append(err)
    return np.stack(values),dict(total=total,r50=target,zero=False,center=list(center),scales=scales,radius_error=errors)

def controlled(base_patches,actual_increments):
    """Common *actual* increments across paired references and kernel families."""
    base=np.asarray(base_patches,np.float64)
    assert base.ndim==4 and base.shape[2:]==(68,68)
    nr,n=base.shape[:2];positive=np.empty((nr,3,n,68,68),np.float32);audit=[]
    for j,actual in enumerate(actual_increments):
        fields,meta=families(actual)
        maximum=fields.max(0);valid=maximum>1e-12
        headroom=(255.-base[:,j,16:49,16:49]).min(0)
        gain=max(0.,min(1.,float(np.min(headroom[valid]/maximum[valid])))) if valid.any() else 1.
        increments=gain*fields
        for r in range(nr):
            for f in range(3):
                value=base[r,j].copy();value[16:49,16:49]+=increments[f]
                assert value.max()<=255.000001 and value.min()>=-.000001
                positive[r,f,j]=value
        effective=positive[:, :, j,16:49,16:49].astype(np.float64)-base[:,None,j,16:49,16:49]
        # Float32 conversion is part of the actual input, with small roundoff.
        np.testing.assert_allclose(effective,np.broadcast_to(increments[None],effective.shape),atol=2e-5,rtol=2e-5)
        totals=increments.sum((1,2));np.testing.assert_allclose(totals,totals[0],rtol=2e-10,atol=1e-10)
        audit.append(dict(meta,gain=gain,effective_l1=totals.tolist(),
                          effective_l2_squared=(increments**2).sum((1,2)).tolist(),
                          effective_peak=increments.max((1,2)).tolist(),zero_gain=gain==0.,
                          float32_actual_l1=effective.sum((2,3)).tolist(),
                          float32_actual_l2_squared=(effective**2).sum((2,3)).tolist(),
                          float32_actual_peak=effective.max((2,3)).tolist(),
                          max_float32_increment_error=float(abs(effective-increments[None]).max())))
    return positive,audit
