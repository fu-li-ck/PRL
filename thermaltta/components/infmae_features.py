from __future__ import annotations

import argparse

import importlib

from pathlib import Path

import sys

import numpy as np

import torch

def load_infmae(checkpoint, repository='third_party/InfMAE'):
    repository=Path(repository).resolve()
    sys.path.insert(0,str(repository))
    try:
        module=importlib.import_module('models_infmae_skip4')
        if Path(module.__file__).resolve().parent!=repository:
            raise RuntimeError('InfMAE module name collision: use an isolated worker')
        existed='float' in np.__dict__;old=np.__dict__.get('float')
        try:
            np.float=float
            model=module.infmae_vit_base_patch16()
        finally:
            if existed:np.float=old
            else:del np.float
    finally:
        sys.path.remove(str(repository))
    with torch.serialization.safe_globals([argparse.Namespace]):
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    model.load_state_dict(saved['model'],strict=True)
    return model.eval().requires_grad_(False)
