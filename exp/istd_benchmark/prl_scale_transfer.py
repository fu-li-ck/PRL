from __future__ import annotations

import hashlib

import json

from pathlib import Path

import numpy as np

from PIL import Image

ROOT = Path('results/prl_scale_transfer_20261119')

DATA = Path('third_party/BasicIRSTD/datasets/NUDT-SIRST')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def load(path):
    return json.loads(path.read_text())

def image(stem, folder):
    with Image.open(DATA/folder/(stem+'.png')) as im:
        return np.asarray(im.convert('L'))

def arrays(records):
    xs,ys=[],[]
    for r in records:
        raw=image(r['id'],'images')
        gt=image(r['id'],'masks')>0
        assert digest(raw.tobytes())==r['image_sha'] and digest(gt.tobytes())==r['gt_sha']
        xs.append(raw);ys.append(gt)
    return np.stack(xs),np.stack(ys)

def train(scale, root=ROOT):
    import torch
    from exp.istd_benchmark.train_acm_n1_v3 import build_training_model, training_loss, seed_everything
    plan=load(root/'plan.json')
    spec=plan['domains'][scale]
    folder=root/scale
    folder.mkdir(exist_ok=True)
    seed_everything(plan['seed'])
    rng=np.random.default_rng(plan['seed'])
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    raw,gt=arrays(spec['train'])
    valid,vgt=arrays(spec['validation'])
    mean,std=float(raw.mean()),float(raw.std())
    def inputs(a): return ((torch.tensor(a,device='cuda',dtype=torch.float32)-mean)/std).unsqueeze(1)
    x,v=inputs(raw),inputs(valid)
    y=torch.tensor(gt,device='cuda',dtype=torch.float32).unsqueeze(1)
    vy=torch.tensor(vgt,device='cuda').unsqueeze(1)
    net=build_training_model('ACM').cuda()
    init_sha=digest(b''.join(t.detach().cpu().numpy().tobytes() for t in net.state_dict().values()))
    optim=torch.optim.Adam(net.parameters(),lr=plan['lr'])
    best=-1.
    best_epoch=0
    history=[]
    for epoch in range(1,plan['epochs']+1):
        net.train()
        order=rng.permutation(len(x))
        losses=[]
        for idx in order.reshape(-1,plan['batch_size']):
            bx,by=x[idx],y[idx]
            for axis in (-1,-2):
                if rng.random()<.5:
                    bx,by=bx.flip([axis]),by.flip([axis])
            optim.zero_grad(set_to_none=True)
            loss=training_loss(net,net(bx),by,'ACM')
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            loss.backward()
            optim.step()
            losses.append(loss.detach())
        row=dict(epoch=epoch,loss=torch.stack(losses).mean().item())
        if epoch%5==0:
            net.eval()
            with torch.no_grad():
                preds=torch.cat([net(z) for z in v.split(plan['batch_size'])])>.5
                score=((preds&vy).sum()/(preds|vy).sum().clamp(min=1)).item()
            row['validation_iou']=score
            if score>best:
                best,best_epoch=score,epoch
                tmp=folder/'best.tmp'
                torch.save(dict(state_dict=net.state_dict(),epoch=epoch),tmp)
                tmp.replace(folder/'best.pth')
            print(scale,epoch,round(score,4),flush=True)
        history.append(row)
        write(folder/'history.json',history)
    write(folder/'training.json',dict(best_epoch=best_epoch,validation_iou=best,init_sha=init_sha,
          optimizer_steps=len(x)//plan['batch_size']*plan['epochs'],normalization=dict(mean=mean,std=std),
          checkpoint_sha=digest((folder/'best.pth').read_bytes()),plan_sha=digest((root/'plan.json').read_bytes())))
