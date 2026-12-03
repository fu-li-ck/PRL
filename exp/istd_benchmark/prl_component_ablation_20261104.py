from __future__ import annotations




import numpy as np

import torch

from torch.nn import functional as F

from exp import model_zoo

from exp.tta_methods import collect_prediction_head

from exp.istd_benchmark.rfe_scale_iteration import scale_patches

from exp.istd_benchmark.rfe_candidate_context_exploration import context_sites, independent_images

from thermaltta.components.infmae_local_features import local68


class DetectorEncoder:
    def __init__(self, detector, kind, norm, device):
        self.net = detector.eval().requires_grad_(False)
        self.kind, self.norm, self.device = kind, norm, device
        self.head_name, head = collect_prediction_head(detector)
        self.channels = head.in_channels
        self.capture = []
        self.hook = head.register_forward_pre_hook(lambda _, args: self.capture.append(args[0].detach()))

    def encode(self, images):
        prior = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
                return self._encode(images)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prior

    def _encode(self, images):
        if not len(images):return np.empty((0,self.channels*9),np.float32)
        values=[]
        for j in range(0,len(images),4):
            t=torch.stack([model_zoo.prep_input(im,self.kind,self.norm,0) for im in images[j:j+4]]).to(self.device)
            assert t.shape[-2:]==(96,96)
            self.capture.clear(); self.net(t)
            assert len(self.capture)==1, (self.head_name,len(self.capture))
            f=self.capture.pop(); h,w=f.shape[-2:]
            assert 96%h==0 and 96%w==0 and 16%(96//h)==0 and 52%(96//h)==0
            ys,xs=96//h,96//w
            roi=f[:,:,16//ys:52//ys,16//xs:52//xs]
            values.append(F.adaptive_avg_pool2d(roi,(3,3)).flatten(1).cpu().numpy())
        out=np.concatenate(values)
        assert np.isfinite(out).all()
        return out

    def close(self):
        self.hook.remove()

def paired_patches(raw,s,c,labels,i):
    sites,values,bg,_=scale_patches(raw,i)
    n=max(0,len(sites)-max(1,len(sites)//4))
    positive=[local68(raw,site,v) for site,v in zip(sites[:n],values[0,:n])]
    reference=[local68(raw,site,v) for site,v in zip(sites[:n],bg[:n])]
    locations=context_sites(s,c,labels,maximum=n)
    context=independent_images(raw,locations,i); k=len(locations)
    positive+=context[:k];reference+=context[k:2*k]
    return positive,reference
