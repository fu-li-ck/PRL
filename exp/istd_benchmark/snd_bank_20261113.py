from __future__ import annotations

import functools

import gzip

import pickle

import random

from pathlib import Path

import cv2

import numpy as np

import torch

from PIL import Image

from exp.istd_benchmark.recent_sfda_preflight_20261112 import atomic_json

class Bank:
    def __init__(self,task,folder):
        self.task=task;self.folder=Path(folder);self.history=[];self.stable=[];self.mix_labels=[];self.meta=[];self.donors=[];self.file=None;self.digest=None
    @functools.lru_cache(maxsize=8)
    def raw(self,index):
        rec=self.task['train_images'][index]
        if set(rec)!={'name','image'}:raise RuntimeError('Training annotation paths forbidden')
        with Image.open(rec['image']) as im:return np.asarray(im.convert('L')).copy()
    def save(self,step):
        from exp.istd_benchmark.run_ccrc_20261112 import sha
        path=self.folder/f'bank_{step:08d}.pkl.gz';tmp=path.with_suffix('.pkl.tmp')
        with gzip.open(tmp,'wb',compresslevel=1) as f:pickle.dump(dict(history=self.history,stable=self.stable,mix_labels=self.mix_labels,meta=self.meta,donors=self.donors),f,protocol=4)
        tmp.replace(path);self.file=path;self.digest=sha(path)
    def restore(self,path,digest):
        from exp.istd_benchmark.run_ccrc_20261112 import sha
        path=Path(path);assert sha(path)==digest
        with gzip.open(path,'rb') as f:v=pickle.load(f)
        self.file=path;self.digest=digest
        for key in ['history','stable','mix_labels','meta','donors']:setattr(self,key,v[key])
    @torch.no_grad()
    def refresh(self,model,prepare,guard,step,smoke=False):
        model.eval();predictions=[];confidence=[];stability=[]
        n=min(8,len(self.task['train_images'])) if smoke else len(self.task['train_images'])
        for i in range(n):
            guard();raw=self.raw(i);image=prepare(raw)[None].cuda();z=model(image)[0,0,:raw.shape[0],:raw.shape[1]]
            p=z.sigmoid().cpu().numpy();label=(p>.5).astype('uint8');predictions.append(label)
            confidence.append(np.maximum(p,1-p))
            if self.history:
                old=self.history[i];stability.append([np.count_nonzero((old==c)&(label==c))/(np.count_nonzero((old==c)|(label==c))+1e-8) for c in range(2)])
            atomic_json(self.folder/'STATUS.json',dict(state='refreshing_neighbors',observed_images=i+1,total=n,step=step,updated_unix=__import__('time').time()))
        self.stable=[];self.mix_labels=[];coverage=[]
        # Initial bank: median and90th-percentile pixel confidence by class.
        # Later banks: the same quantiles of image-wise historical IoU per class.
        thresholds=[];high=[]
        for c in range(2):
            values=np.array([v[c] for v in stability if v[c]>0]) if self.history else np.concatenate([p[l==c] for p,l in zip(confidence,predictions)])
            values=np.sort(values)
            thresholds.append(float(values[min(int(np.round(len(values)*.5)),len(values)-1)]) if len(values) else 0.)
            high.append(float(values[min(int(np.round(len(values)*.9)),len(values)-1)]) if len(values) else 0.)
        for i,label in enumerate(predictions):
            stable=label.copy();mixed=label.copy()
            for c in range(2):
                if self.history:
                    if stability[i][c]<thresholds[c]:stable[stable==c]=255
                    if stability[i][c]<high[c]:mixed[mixed==c]=255
                else:
                    stable[(label==c)&(confidence[i]<thresholds[c])]=255
                    mixed[(label==c)&(confidence[i]<high[c])]=255
            self.stable.append(stable);self.mix_labels.append(mixed);coverage.append(int((stable!=255).sum()))
        self.meta=sorted(range(n),key=lambda i:coverage[i],reverse=True)[:max(1,int(n*.01))]
        self.donors=[i for i,m in enumerate(self.mix_labels) if (m==1).any() and np.mean(m==255)<=.98]
        self.history=predictions;self.save(step)
        atomic_json(self.folder/'BANK_SUMMARY.json',dict(step=step,images=n,confidence_initial=not bool(stability),thresholds=thresholds,
            high_thresholds=high,meta_images=self.meta,foreground_donors=len(self.donors),supervised_pixels=sum(coverage)))
    def paste(self,raw):
        output=raw.copy();labels=np.full(raw.shape,255,dtype=np.uint8)
        if not self.donors:return output,labels
        donor=random.choice(self.donors);mask=self.mix_labels[donor]==1;image=self.raw(donor)
        count,components=cv2.connectedComponents(mask.astype('uint8'),connectivity=8)
        available=[i for i in range(1,count) if np.count_nonzero(components==i)>=1]
        random.shuffle(available)
        for c in available:
            yy,xx=np.where(components==c);y,x=yy.min(),xx.min();h,w=yy.max()-y+1,xx.max()-x+1
            scale=1+np.random.random()*.2;nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
            if nh>=raw.shape[0] or nw>=raw.shape[1]:continue
            crop=cv2.resize(image[y:y+h,x:x+w],(nw,nh),interpolation=cv2.INTER_NEAREST)
            part=cv2.resize((components[y:y+h,x:x+w]==c).astype('uint8'),(nw,nh),interpolation=cv2.INTER_NEAREST)>0
            ny=random.randrange(raw.shape[0]-nh);nx=random.randrange(raw.shape[1]-nw)
            output[ny:ny+nh,nx:nx+nw][part]=crop[part];labels[ny:ny+nh,nx:nx+nw][part]=1
        return output,labels
    def crop(self,index,meta=False,strong=True,match_labels=None):
        if meta:
            available=self.meta
            # Released sampler weights matching class sets by their cube.
            present=set(np.unique(match_labels))-{255} if match_labels is not None else {0,1}
            weights=np.array([len(present&(set(np.unique(self.stable[i]))-{255}))**3 for i in available],dtype=float)
            weights=weights/weights.sum() if weights.sum()>0 else np.full(len(available),1/len(available))
            index=int(np.random.choice(available,p=weights))
        raw=self.raw(index).copy();label=self.stable[index].copy()
        raw,mix=self.paste(raw)
        if meta:label=np.where(mix!=255,mix,label)
        p=256;pad=((0,max(0,p-raw.shape[0])),(0,max(0,p-raw.shape[1])))
        raw=np.pad(raw,pad);label=np.pad(label,pad,constant_values=255);mix=np.pad(mix,pad,constant_values=255)
        y=random.randrange(raw.shape[0]-p+1);x=random.randrange(raw.shape[1]-p+1)
        raw=raw[y:y+p,x:x+p].copy();label=label[y:y+p,x:x+p].copy();mix=mix[y:y+p,x:x+p].copy()
        if random.random()<.5:raw=raw[:,::-1].copy();label=label[:,::-1].copy();mix=mix[:,::-1].copy()
        weak=raw.astype('float32');augmented=weak.copy()
        if strong:
            # Grayscale specialization of released brightness/contrast jitter.
            augmented=augmented*random.uniform(.5,1.5)
            mean=augmented.mean();augmented=(augmented-mean)*random.uniform(.5,1.5)+mean
            augmented=augmented.clip(0,255)
        return weak,augmented,label,mix
