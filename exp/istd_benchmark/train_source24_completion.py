"""Isolated source-only training of four missing architecture/domain checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import hashlib

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/source24_completion_20260916'
JOBS={0:[('DNANet','NUAA-SIRST-SV-V77'),('MSHNet','NUAA-SIRST-SV-V77')],
      3:[('SCTransNet','NUAA-SIRST-SV-V77'),('SCTransNet','IRSTD-1K-SV')]}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(model):
    from exp.istd_benchmark.train_acm_n1_v3 import build_training_model
    if model!='MSHNet':return build_training_model(model),None
    from exp.model_zoo import _load_from_file
    model_module=_load_from_file('source24_msh',str(ROOT/'third_party/MSHNet/model/MSHNet.py'))
    # Released loss.py has one stray leading space before its first import.
    # Remove only that outer whitespace at import, retaining the loss equations.
    path=ROOT/'third_party/MSHNet/model/loss.py';scope={'__name__':'source24_msh_loss'}
    exec(compile(path.read_text().lstrip(),str(path),'exec'),scope)
    return model_module.MSHNet(3),scope['SLSIoULoss']()


def input_for_model(x,model):
    if model!='MSHNet':return x
    import torch
    from exp.model_zoo import IMAGENET_MEAN,IMAGENET_STD
    y=(x/255.).repeat(1,3,1,1)
    mean=torch.tensor(IMAGENET_MEAN,device=y.device,dtype=y.dtype)[None,:,None,None]
    std=torch.tensor(IMAGENET_STD,device=y.device,dtype=y.dtype)[None,:,None,None]
    return (y-mean)/std


def loss_forward(net,x,mask,model,lossfun,epoch):
    import torch.nn.functional as F
    from exp.istd_benchmark.train_acm_n1_v3 import training_loss
    if model!='MSHNet':return training_loss(net,net(x),mask,model)
    masks,pred=net(x,epoch>5)
    loss=lossfun(pred,mask,5,epoch)
    labels=mask
    for j,p in enumerate(masks):
        if j>0:labels=F.max_pool2d(labels,2,2)
        loss=loss+lossfun(p,labels,5,epoch)
    return loss/(len(masks)+1)


def worker(model,dataset,gpu,smoke,learning_rate=None,optimizer_name=None):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    import torch
    from torch.utils.data import DataLoader
    from exp.istd_benchmark import train_acm_n1_v3 as base
    torch.set_num_threads(1);base.seed_everything(42)
    ds=ROOT/'third_party/BasicIRSTD/datasets'/dataset
    partition=json.loads((ds/'partition_metadata.json').read_text());normalization=partition['normalization']
    train_ids=(ds/'img_idx'/f'train_{dataset}.txt').read_text().split()
    val_ids=(ds/'img_idx'/f'test_{dataset}.txt').read_text().split()
    assert not set(train_ids)&set(val_ids)
    folder=OUT/('smoke' if smoke else 'source')/f'{model}_{dataset}'
    folder.mkdir(parents=True,exist_ok=False)
    # Basic loader provides shared crops/flips; MSHNet receives raw DN here,
    # converted into the same 3-channel ImageNet normalization as deployment.
    norm={'mean':0.,'std':1.} if model=='MSHNet' else normalization
    train=base.TrainSetLoader(str(ds.parent),dataset,256,norm)
    val=base.TestSetLoader(str(ds.parent),dataset,dataset,norm)
    loader=DataLoader(train,batch_size=2,shuffle=True,num_workers=0 if smoke else 2,drop_last=True)
    validation=DataLoader(val,batch_size=1,shuffle=False,num_workers=0 if smoke else 2)
    guard=base.ThermalGuard(gpu,80,72)
    # Unlike the historical training utility, fail closed if telemetry disappears.
    def guarded():
        if guard.temperature() is None:raise RuntimeError('Missing GPU temperature')
        guard.wait_if_hot()
        if guard.temperature() is None:raise RuntimeError('Missing GPU temperature')
    guarded();net,lossfun=build(model);net=net.cuda()
    lr=learning_rate if learning_rate is not None else (.05 if model in ('MSHNet','DNANet') else 1e-4)
    optimizer_name=optimizer_name or ('Adagrad' if model in ('MSHNet','DNANet') else 'Adam')
    optimizer=getattr(torch.optim,optimizer_name)(net.parameters(),lr=lr)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,min_lr=1e-6)
    config=dict(model=model,dataset=dataset,normalization=normalization,train=len(train),val=len(val),
        train_ids_sha=sha(ds/'img_idx'/f'train_{dataset}.txt'),val_ids_sha=sha(ds/'img_idx'/f'test_{dataset}.txt'),
        seed=42,batch=2,patch=256,max_epochs=300,min_epochs=80,eval_interval=5,patience=12,
        min_delta=.0005,threshold=.5,optimizer=type(optimizer).__name__,lr=lr,
        gpu=gpu,pause=80,resume=72,source_validation_only=True,
        inference_msh_warm_flag=False,smoke=smoke)
    write(folder/'train_config.json',config)
    best=-1.;best_epoch=0;bad=0;history=[]
    epochs=1 if smoke else 300
    for epoch in range(1,epochs+1):
        started=time.time();net.train();losses=[]
        for i,(x,y) in enumerate(loader):
            guarded();x=input_for_model(x.cuda(),model);y=y.cuda()
            loss=loss_forward(net,x,y,model,lossfun,epoch)
            assert torch.isfinite(loss),'Non-finite loss'
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();losses.append(float(loss.detach()))
            if smoke and i==1:break
        row=dict(epoch=epoch,train_loss=sum(losses)/len(losses),lr=optimizer.param_groups[0]['lr'],temperature=guard.temperature())
        if smoke or epoch%5==0:
            net.eval();intersection=union=0;niou=0;count=0
            with torch.no_grad():
                for i,(x,y,size,_) in enumerate(validation):
                    guarded();x=input_for_model(x.cuda(),model);y=y.cuda()
                    out=net(x,False)[1].sigmoid() if model=='MSHNet' else net(x)
                    if isinstance(out,(list,tuple)):out=out[-1]
                    h,w=int(size[0]),int(size[1]);pred=out[0,0,:h,:w]>.5;target=y[0,0,:h,:w]>.5
                    inter=int((pred&target).sum());un=int((pred|target).sum())
                    intersection+=inter;union+=un;niou+=inter/max(un,1);count+=1
                    if smoke and i==1:break
            iou=intersection/max(union,1);row['validation']=dict(iou=iou,niou=niou/count);scheduler.step(iou)
            improved=iou>best+.0005
            if improved:best=iou;best_epoch=epoch;bad=0
            else:bad+=1
            state=dict(epoch=epoch,state_dict=net.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),best_iou=best,best_epoch=best_epoch,bad_evaluations=bad,
                history=history+[row],normalization=normalization,dataset_name=dataset,model=model)
            base.save_checkpoint(folder/f'{model}_last.pth.tar',state)
            if improved:base.save_checkpoint(folder/f'{model}_best.pth.tar',state)
        row['seconds']=time.time()-started;history.append(row)
        write(folder/'history.json',history);write(folder/'status.json',dict(state='running',epoch=epoch,best_iou=best,best_epoch=best_epoch,pid=os.getpid()))
        print(json.dumps(row),flush=True)
        if epoch>=80 and bad>=12:break
        time.sleep(3)
    # Check that produced keys load into the exact deployment constructor.
    from exp import model_zoo
    checkpoint=folder/f'{model}_best.pth.tar';deployed=model_zoo.build_model(model,str(checkpoint),'cpu')[0]
    stored=torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict']
    actual=deployed.core.state_dict();assert set(stored)==set(actual)
    assert all(torch.equal(stored[k],actual[k]) for k in stored)
    summary=dict(state='complete',smoke=smoke,model=model,dataset=dataset,best_iou_at_05=best,
        best_epoch=best_epoch,last_epoch=history[-1]['epoch'],checkpoint=str(checkpoint),checkpoint_sha=sha(checkpoint),deployable_keys_exact=True)
    write(folder/'training_summary.json',summary);write(folder/'status.json',summary)


def queue(gpu):
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/f'queue_gpu{gpu}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    failures=[]
    for model,dataset in JOBS[gpu]:
        for smoke in (True,False):
            folder=OUT/('smoke' if smoke else 'source')/f'{model}_{dataset}'
            if (folder/'training_summary.json').exists():continue
            if folder.exists():failures.append(dict(model=model,dataset=dataset,reason='partial folder'));break
            pids=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
            if pids:raise RuntimeError('GPU occupied: '+pids)
            write(OUT/f'queue_gpu{gpu}.json',dict(state='smoke' if smoke else 'training',model=model,dataset=dataset,gpu=gpu,pid=os.getpid()))
            cmd=[sys.executable,'-m','exp.istd_benchmark.train_source24_completion','--worker','--gpu',str(gpu),'--model',model,'--dataset',dataset]
            if smoke:cmd+=['--smoke']
            log=OUT/f'{model}_{dataset}_{"smoke" if smoke else "train"}.log'
            with log.open('x') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            if r.returncode:failures.append(dict(model=model,dataset=dataset,smoke=smoke,code=r.returncode));break
    write(OUT/f'queue_gpu{gpu}.json',dict(state='complete' if not failures else 'finished_with_failures',failures=failures))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--queue',action='store_true');p.add_argument('--worker',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--gpu',type=int,choices=(0,3),required=True);p.add_argument('--model',choices=('DNANet','MSHNet','SCTransNet'));p.add_argument('--dataset')
    p.add_argument('--output-root',type=Path)
    p.add_argument('--learning-rate',type=float)
    p.add_argument('--optimizer',choices=('Adagrad','Adam'))
    a=p.parse_args()
    if a.output_root is not None:OUT=a.output_root.resolve()
    if a.queue and (a.learning_rate is not None or a.optimizer is not None):p.error('Optimizer overrides are worker-only')
    if a.queue:queue(a.gpu)
    elif a.worker:worker(a.model,a.dataset,a.gpu,a.smoke,a.learning_rate,a.optimizer)
    else:p.error('Choose --queue or --worker')
