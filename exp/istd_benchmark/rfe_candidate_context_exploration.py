from __future__ import annotations

import numpy as np

from scipy.ndimage import distance_transform_edt, maximum_filter

from exp.istd_benchmark import rfe_observed_background_exploration as observed

def independent_images(raw,sites,frame):
    images=[[],[],[]]
    for site in sites:
        patch=observed.local68(raw,site)
        centers=np.array([[32,32]])
        seed=np.random.SeedSequence([1111,frame,int(site[0]),int(site[1])])
        edited,meta=observed.interventions(patch,centers,np.random.default_rng(seed))
        b=observed.patches(patch,centers)
        p,e,_=observed.prepare(dict(sites=centers,base_raw=b,
            compact_raw=observed.patches(edited['compact'],centers),
            elongated_raw=observed.patches(edited['elongated'],centers)),meta)
        for dest,value in zip(images,(p[0],b[0],e['short_energy'][0])):
            dest.append(observed.local68(patch,(32,32),value))
    return [x for group in images for x in group]

def context_sites(source,current,labels,maximum=12,guard=9,radius=34):
    occupied=labels>0
    valid=maximum_filter(occupied.astype(np.uint8),size=guard,mode='constant')==0
    if occupied.any():valid &= distance_transform_edt(~occupied)<=radius
    valid[:17]=False;valid[-17:]=False;valid[:,:17]=False;valid[:,-17:]=False
    score=np.maximum(source,current).copy();score[~valid]=-np.inf
    sites=[]
    for _ in range(maximum):
        y,x=np.unravel_index(int(np.argmax(score)),score.shape)
        if not np.isfinite(score[y,x]):break
        sites.append((y,x));score[max(0,y-16):y+17,max(0,x-16):x+17]=-np.inf
    return np.asarray(sites,int).reshape(-1,2)
