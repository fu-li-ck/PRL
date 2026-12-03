from __future__ import annotations

import torch

from torch import nn

from torch.nn import functional as F

from .snd import head_forward

def binary_loss(logits,labels,ignore_index=255,reduction='none'):
    if logits.ndim!=4 or logits.shape[1]!=1 or labels.shape!=logits[:,0].shape:
        raise ValueError('Binary SND loss shape mismatch')
    if labels.dtype!=torch.long:raise TypeError('SND labels must be int64')
    cpu=labels.detach().cpu()
    if not bool(((cpu==0)|(cpu==1)|(cpu==ignore_index)).all()):
        raise ValueError('Invalid SND binary labels: '+repr(torch.unique(cpu).tolist()))
    z=logits[:,0]
    values=torch.where(labels==1,F.softplus(-z),F.softplus(z))
    values=torch.where(labels==ignore_index,torch.zeros_like(values),values)
    if reduction=='none':return values
    if reduction=='sum':return values.sum()
    if reduction=='mean':return values.sum()/(labels!=ignore_index).sum()
    raise ValueError('Unknown reduction')

def meta_pixel_weights(head,features,labels,val_features,val_labels,mixed):
    parameters=[p.detach().clone().requires_grad_(True) for p in head.parameters()]
    weight=nn.Parameter(torch.ones_like(labels,dtype=features.dtype))
    optimiser=torch.optim.Adam([weight],lr=.9)
    virtual=head_forward(head,features.detach(),parameters,labels.shape[-2:])
    inner=(binary_loss(virtual,labels)*weight).mean()
    gradient=torch.autograd.grad(inner,parameters,create_graph=True)
    updated=[p-.1*g for p,g in zip(parameters,gradient)]
    pred=head_forward(head,val_features.detach(),updated,val_labels.shape[-2:])
    outer=binary_loss(pred,val_labels).mean()
    weight.grad,=torch.autograd.grad(outer,weight)
    optimiser.step()
    with torch.no_grad():
        uncertainty=weight.detach().clone();uncertainty[mixed!=255]=1.
        result=.5+.5*(uncertainty-1).exp()
    return result,dict(meta_validation_loss=float(outer.detach()),meta_weight_min=float(result.min()),meta_weight_max=float(result.max()))
