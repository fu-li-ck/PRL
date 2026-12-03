from __future__ import annotations

import numpy as np

import torch

from torch import nn

from torch.nn import functional as F

def local68(raw,center,edited=None):
    y,x=map(int,center)
    yy=np.clip(np.arange(y-32,y+36),0,raw.shape[0]-1)
    xx=np.clip(np.arange(x-32,x+36),0,raw.shape[1]-1)
    out=np.asarray(raw)[np.ix_(yy,xx)].astype(np.float32).copy()
    if edited is not None:
        assert np.asarray(edited).shape==(33,33)
        out[16:49,16:49]=edited
    return out

class ShallowLocalEncoder(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.embedding=model.patch_embed1
        self.blocks=model.blocks1
        assert self.embedding.proj.kernel_size==(4,4) and self.embedding.proj.stride==(4,4)
        assert len(self.blocks)==2
        assert all(b.attn.kernel_size==(5,5) and b.attn.dilation==(1,1) for b in self.blocks)
        self.eval().requires_grad_(False)

    def forward(self,t):
        assert t.ndim==4 and t.shape[1]==3 and t.shape[-2:]==(t.shape[-1],t.shape[-1])
        assert t.shape[-1] in (68,224)
        x=self.embedding.proj(t)
        x=self.embedding.norm(x.permute(0,2,3,1)).permute(0,3,1,2)
        x=self.embedding.act(x)
        for block in self.blocks:x=block(x)
        start=4 if t.shape[-1]==68 else 24
        return F.adaptive_avg_pool2d(x[:,:,start:start+9,start:start+9],(3,3)).flatten(1)

@torch.no_grad()
def encode_local(model,images,batch=4):
    if not len(images):return np.empty((0,2304),np.float32)
    device=next(model.parameters()).device;output=[]
    for start in range(0,len(images),batch):
        t=torch.as_tensor(np.stack(images[start:start+batch]),device=device)[:,None].repeat(1,3,1,1)
        output.append(model((t/255.-.425)/.200).cpu().numpy())
    return np.concatenate(output)
