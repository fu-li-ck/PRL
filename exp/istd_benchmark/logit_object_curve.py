from __future__ import annotations

import numpy as np

from exp.istd_benchmark.curve_method_necessity import counts

from exp.istd_benchmark.diagnose_persistent_readouts import mask_from

def local_logit_steps(labels,records,scores,target,cold=False):
    s=np.asarray(scores,np.float64)
    if s.shape!=(len(records),) or not np.isfinite(s).all():raise ValueError('Aligned finite scores required')
    if cold:return counts(labels>0,target),{}
    initial=counts(mask_from(labels,records,np.ones(len(s))),target);previous=initial;events={}
    for t in np.unique(s):
        current=counts(mask_from(labels,records,(s>t).astype(float)),target)
        events[float(t)]=current-previous;previous=current
    return initial,events

def logit_curve(initial,events):
    state=initial.copy();points=[]
    # None denotes a threshold below every attained finite score.
    for t in [None,*sorted({0.,*events})]:
        if t is not None:state+=events.get(t,np.zeros(6,np.int64))
        tp,fp,fn,area,total,images=state.tolist()
        points.append(dict(threshold_logit=t,Pd=tp/max(tp+fn,1),Fa=area/max(total,1),
                           FT=fp/max(images,1),tp=tp,fp=fp,fn=fn))
    return points
