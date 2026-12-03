from __future__ import annotations

import copy

import random

import numpy as np

from PIL import Image

import torch

from exp import model_zoo

CONFIG=dict(pls_epochs=100,fas_epochs=100,batch=4,patch=256,pls_lr=.01,fas_lr=.001,
            momentum=.99,alpha=.01,gamma=.1,fda_max=.15,seed=42)

class Dataset:
    def __init__(self,task):
        self.task=task;self.kind=model_zoo.kind_of(task['data']['model'])
    def __len__(self):return len(self.task['train_images'])
    def sample(self,index):
        rec=self.task['train_images'][index]
        if set(rec)!={'name','image'}:raise RuntimeError('Training annotation access denied')
        with Image.open(rec['image']) as im:raw=np.asarray(im.convert('L')).copy()
        p=CONFIG['patch'];raw=np.pad(raw,((0,max(0,p-raw.shape[0])),(0,max(0,p-raw.shape[1]))))
        y=random.randrange(raw.shape[0]-p+1);x=random.randrange(raw.shape[1]-p+1)
        return raw[y:y+p,x:x+p].copy()
    def tensor(self,raw):
        # Floating FDA image must retain its effective amplitudes, no uint8 wrap.
        if self.kind=='mshnet':
            t=torch.from_numpy(raw.astype('float32')/255)[None].repeat(3,1,1)
            return (t-t.new_tensor(model_zoo.IMAGENET_MEAN)[:,None,None])/t.new_tensor(model_zoo.IMAGENET_STD)[:,None,None]
        norm=self.task['data']['preprocessing']
        return torch.from_numpy((raw.astype('float32')-norm['mean'])/norm['std'])[None]

def pack(model,teacher,opt,progress,contract):
    return copy.deepcopy(dict(model=model.state_dict(),teacher=teacher.state_dict(),optimizer=opt.state_dict(),
        progress=progress,contract=contract,python=random.getstate(),numpy=np.random.get_state(),
        torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()))

def unpack(state,model,teacher,opt):
    model.load_state_dict(state['model']);teacher.load_state_dict(state['teacher']);opt.load_state_dict(state['optimizer'])
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])
    return copy.deepcopy(state['progress'])
