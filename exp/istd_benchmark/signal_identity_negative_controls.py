from __future__ import annotations

import numpy as np

KINDS=('short_energy','short_peak','long_energy','long_peak')

def controlled_pairs(base,compact,elongated,sigma):
    base=np.asarray(base,np.float64)
    positive=np.maximum(np.asarray(compact,np.float64)-base,0)
    short=np.maximum(np.asarray(elongated,np.float64)-base,0)
    # Keep orientation from the already generated structure, not a new cue.
    yy,xx=np.mgrid[-16:17,-16:17]
    total=max(float(short.sum()),1e-12)
    cy,cx=float((short*yy).sum()/total),float((short*xx).sum()/total)
    y,x=yy-cy,xx-cx
    cov=np.array([[(short*y*y).sum(),(short*y*x).sum()],
                  [(short*y*x).sum(),(short*x*x).sum()]])/total
    _,vectors=np.linalg.eigh(cov);dy,dx=vectors[:,-1]
    along=y*dy+x*dx;across=-y*dx+x*dy
    long=np.exp(-.5*((along/(12*sigma))**2+(across/sigma)**2))
    norm=float(np.linalg.norm(positive));peak=float(positive.max())
    fields={}
    for length,field in [('short',short),('long',long)]:
        fields[length+'_energy']=field*(norm/max(float(np.linalg.norm(field)),1e-12))
        fields[length+'_peak']=field*(peak/max(float(field.max()),1e-12))
    # A single common gain preserves all within-pair equalities and supplies
    # the SAME positives in all four controlled training arms, without clip.
    maximum=np.maximum.reduce([positive,*fields.values()])
    valid=maximum>0
    gain=min(1.,float(np.min((255-base)[valid]/maximum[valid]))) if valid.any() else 1.
    gain=max(0.,gain)
    output={k:(base+gain*v).astype(np.float32) for k,v in fields.items()}
    pos=(base+gain*positive).astype(np.float32)
    return pos,output,dict(gain=gain,positive_l2=norm,positive_peak=peak)

def prepare(bank,generation):
    out={k:[] for k in KINDS};positives=[];meta=[]
    for j in range(len(bank['sites'])):
        p,n,m=controlled_pairs(bank['base_raw'][j],bank['compact_raw'][j],bank['elongated_raw'][j],generation[j]['sigma'])
        positives.append(p);meta.append(m)
        for k in KINDS:out[k].append(n[k])
    return np.asarray(positives,np.float32).reshape(-1,33,33),{
        k:np.asarray(v,np.float32).reshape(-1,33,33) for k,v in out.items()},meta
