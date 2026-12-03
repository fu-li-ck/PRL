from __future__ import annotations

import torch

from torch import nn

from torch.nn import functional as F

def binary_logits(value):
    return torch.cat((torch.zeros_like(value),value),dim=1)

def head_forward(head,features,parameters,shape):
    result=F.conv2d(features,parameters[0],parameters[1] if head.bias is not None else None,
                    head.stride,head.padding,head.dilation,head.groups)
    return F.interpolate(result,size=shape,mode='bilinear',align_corners=False)

def freeze_bn(model):
    for layer in model.modules():
        if isinstance(layer,nn.modules.batchnorm._BatchNorm):
            layer.eval()
            # Released backbone uses FrozenBatchNorm2d: affine terms are
            # buffers there, rather than trainable BN parameters.
            for parameter in layer.parameters():parameter.requires_grad_(False)

@torch.no_grad()
def parameter_ema(student,teacher,alpha):
    for p,q in zip(student.parameters(),teacher.parameters()):q.lerp_(p,1-alpha)
