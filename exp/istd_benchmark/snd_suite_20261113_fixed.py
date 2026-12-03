from __future__ import annotations

import copy

import fcntl

import random

import time

from pathlib import Path

import numpy as np

import torch

from torch.nn import functional as F

from exp import model_zoo

from exp.tta_methods import collect_prediction_head

from exp.istd_benchmark.run_ccrc_20261112 import LogitModel, sha, save_checkpoint

from exp.istd_benchmark.ccrc_remote_suite_20261113 import evaluate, load

from exp.istd_benchmark.prosfda_suite_20261113 import Dataset, pack, unpack

from exp.istd_benchmark.recent_sfda_preflight_20261112 import atomic_json, definitions

from exp.istd_benchmark.snd_bank_20261113 import Bank

from thermaltta.components.snd import binary_logits, freeze_bn, parameter_ema

from thermaltta.components.snd_binary_loss_20261113 import binary_loss, meta_pixel_weights

OUT=Path('results/snd_20261113');METHOD='snd_cvpr2024_binary_port'

OUT=Path('results/snd_20261113');METHOD='snd_cvpr2024_binary_port'

class Features(LogitModel):
    def capture(self,module,inputs,output):self.current_logits=output;self.current_features=inputs[0]

def released():
    scope=dict(torch=torch,F=F,np=np)
    definitions('third_party/SND/core/utils/losses.py',['pseudo_labels_probs','update_running_conf'],scope)
    return scope

def update(student,teacher,opt,image,weak,mixed,meta_image,meta_label,stage,running,functions,meta_provider=None):
    student.train();freeze_bn(student);teacher.eval();opt.zero_grad(set_to_none=True)
    prediction=student(image)
    with torch.no_grad():
        t=teacher(weak);features=teacher.current_features.detach()
        prob=binary_logits(t).softmax(1)
        functions['update_running_conf'](prob,running,.001)
        label=prob.argmax(1) if stage=='meta' else functions['pseudo_labels_probs'](prob,running,.001)[0]
        label=torch.where(mixed!=255,mixed,label).long()
    if stage=='meta':
        if meta_provider is not None:meta_image,meta_label=meta_provider(label)
        student.eval()
        with torch.no_grad():student(meta_image);val_features=student.current_features.detach()
        _,head=collect_prediction_head(teacher.network)
        weights,stats=meta_pixel_weights(head,features,label,val_features,meta_label,mixed)
    else:weights=torch.ones_like(label,dtype=prediction.dtype);stats={}
    loss=(binary_loss(prediction,label,ignore_index=255,reduction='none')*weights).mean()
    if not torch.isfinite(loss) or float(loss.detach())>1e4:raise FloatingPointError('Nonfinite/explosive SND loss')
    loss.backward()
    grads=[p.grad for p in student.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):raise FloatingPointError('Nonfinite SND gradient')
    opt.step()
    stats.update(total=float(loss.detach()),positive_pixels=int((label==1).sum()),valid_pixels=int((label!=255).sum()),pasted_pixels=int((mixed!=255).sum()))
    return stats

def run_job(job,gpu,smoke=False,stability_steps=0):
    plan=load(OUT/'PLAN.json');assert all(sha(p)==v for p,v in plan['code_sha'].items())
    assert sha(job['task_path'])==job['task_sha'];task=load(job['task_path'])
    assert sha(task['data']['checkpoint'])==task['data']['checkpoint_sha']
    folder=OUT/('smoke' if smoke else 'runs')/job['id'];folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(42);random.seed(42);np.random.seed(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    guard=lambda: None;guard()
    dataset=Dataset(task);bank=Bank(task,folder);functions=released()
    def make():return Features(model_zoo.build_model(task['data']['model'],task['data']['checkpoint'],'cuda:0')[0]).cuda()
    def prepared(raw):
        p=32;raw=np.pad(raw,((0,(-raw.shape[0])%p),(0,(-raw.shape[1])%p)))
        return dataset.tensor(raw)
    with (folder/'job.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        student=make();teacher=make().eval().requires_grad_(False)
        progress=dict(stage='warm',epoch=0,cursor=0,permutation=None,step=0,stage_step=0)
        running=torch.full((2,),.001,device='cuda')
        contract=dict(plan_sha=sha(OUT/'PLAN.json'),task_sha=job['task_sha'],job_id=job['id'],smoke=smoke,stability_steps=stability_steps)
        checkpoint=folder/'resume.pt';state=None
        if checkpoint.exists() and not smoke:
            state=torch.load(checkpoint,map_location='cuda:0',weights_only=False);assert state['contract']==contract
            progress=copy.deepcopy(state['progress']);bank.restore(state['bank_path'],state['bank_sha']);running.copy_(state['running_conf'])
            if progress['stage']=='complete':progress['stage']='meta';state['progress']['stage']='meta'
        else:bank.refresh(teacher,prepared,guard,0,smoke)
        durations=[];losses=[];replays=[];epochs_finished={}
        while progress['stage']!='complete':
            stage=progress['stage'];total_epochs=10 if stage=='warm' else 16
            # Official main training reloads the source checkpoint while retaining warm neighbors.
            if stage=='meta' and state is None:
                fresh=make();student.load_state_dict(fresh.state_dict());teacher.load_state_dict(fresh.state_dict());del fresh
                running.fill_(.001)
            _,head=collect_prediction_head(student.network);ids={id(p) for p in head.parameters()}
            opt=torch.optim.SGD([dict(params=[p for p in student.parameters() if id(p) not in ids],lr=2.5e-4),dict(params=list(head.parameters()),lr=2.5e-3)],momentum=.9,weight_decay=5e-4)
            if state is not None:
                progress=unpack(state,student,teacher,opt);state=None
            def save():
                value=pack(student,teacher,opt,progress,contract);value['running_conf']=running.clone();value['bank_sha']=bank.digest;value['bank_path']=str(bank.file);save_checkpoint(checkpoint,value)
                for old in folder.glob('bank_*.pkl.gz'):
                    if old!=bank.file:old.unlink()
            save()
            while progress['epoch']<total_epochs:
                if progress['permutation'] is None:
                    count=len(bank.history);progress.update(permutation=np.random.permutation(count).tolist(),cursor=0)
                if progress['cursor']+4>len(progress['permutation']):
                    progress.update(epoch=progress['epoch']+1,cursor=0,permutation=None)
                    if progress['epoch']%4==0:bank.refresh(teacher,prepared,guard,progress['step'],smoke)
                    save();continue
                guard();start=time.monotonic()
                chosen=progress['permutation'][progress['cursor']:progress['cursor']+4]
                samples=[bank.crop(i) for i in chosen]
                weak=torch.stack([dataset.tensor(s[0]) for s in samples]).cuda()
                image=torch.stack([dataset.tensor(s[1]) for s in samples]).cuda()
                mixed=torch.from_numpy(np.stack([s[3] for s in samples])).long().cuda()
                def meta_provider(labels):
                    val=[bank.crop(0,meta=True,strong=False,match_labels=label.cpu().numpy()) for label in labels.detach()]
                    return torch.stack([dataset.tensor(v[0]) for v in val]).cuda(),torch.from_numpy(np.stack([v[2] for v in val])).long().cuda()
                meta_image=meta_label=None
                # Original max_iter62500 is about84 target epochs: preserve relative LR schedule.
                exposure=progress['epoch']/(84.)
                factor=(1-min(exposure,.99))**.9
                opt.param_groups[0]['lr']=2.5e-4*factor;opt.param_groups[1]['lr']=2.5e-3*factor
                before=pack(student,teacher,opt,progress,contract) if smoke and progress['stage_step']==0 else None
                running_before=running.clone()
                values=update(student,teacher,opt,image,weak,mixed,meta_image,meta_label,stage,running,functions,meta_provider)
                if before is not None:
                    expected=copy.deepcopy(student.state_dict());save_checkpoint(folder/f'{stage}_replay.pt',before)
                    unpack(torch.load(folder/f'{stage}_replay.pt',map_location='cuda:0',weights_only=False),student,teacher,opt);running.copy_(running_before)
                    update(student,teacher,opt,image,weak,mixed,meta_image,meta_label,stage,running,functions,meta_provider)
                    error=max(float((v.double()-expected[k].double()).abs().max()) for k,v in student.state_dict().items())
                    if error>1e-4:raise RuntimeError(f'SND {stage} resume discrepancy {error}')
                    replays.append(dict(stage=stage,difference=error))
                progress.update(cursor=progress['cursor']+4,step=progress['step']+1,stage_step=progress['stage_step']+1)
                progress.update(min_loss=min(progress.get('min_loss',values['total']),values['total']),max_loss=max(progress.get('max_loss',values['total']),values['total']),first_loss=progress.get('first_loss',values),last_loss=values)
                if stage=='meta' or (progress['stage_step']-1)%12==0:parameter_ema(student,teacher,.999 if stage=='meta' else .99)
                torch.cuda.synchronize();elapsed=time.monotonic()-start;durations.append(elapsed);losses.append(values)
                progress['elapsed_seconds']=progress.get('elapsed_seconds',0)+elapsed
                atomic_json(folder/'STATUS.json',dict(state='training',stage=stage,epoch=progress['epoch'],step=progress['step'],stage_step=progress['stage_step'],losses=values,updated_unix=time.time()))
                if progress['step']%25==0:save()
                
                if smoke and progress['stage_step']>=max(2,stability_steps):break
            epochs_finished[stage]=progress['epoch']
            if stage=='warm':
                if not progress.get('neighbors_for_meta_ready'):
                    bank.refresh(teacher,prepared,guard,progress['step'],smoke);progress['neighbors_for_meta_ready']=True
                save()
                progress.update(stage='meta',epoch=0,cursor=0,permutation=None,stage_step=0)
                # New stage optimizer is reconstructed before its first update.
                save_checkpoint(folder/'warm_final.pt',student.state_dict())
            else:progress['stage']='complete'
        save()
        result=dict(complete=True,smoke=smoke,method=METHOD,job_id=job['id'],suite=task['suite'],key=task['key'],progress=progress,epochs_finished=(epochs_finished if smoke else dict(warm=10,meta=16)),
            contract=contract,source_checkpoint_sha=task['data']['checkpoint_sha'],evaluation=evaluate(student,task,folder,guard,smoke),
            training_labels_accessed=False,adaptation_protocol=task['adaptation_protocol'],loss_range=[progress['min_loss'],progress['max_loss']],
            first_loss=progress['first_loss'],last_loss=progress['last_loss'],replays=replays,mean_step_seconds=progress.get('elapsed_seconds',0)/max(1,progress['step']),peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),updated_unix=time.time())
        save_checkpoint(folder/'final_model.pt',student.state_dict());atomic_json(folder/'result.json',result)
        atomic_json(folder/'STATUS.json',dict(state='complete',updated_unix=time.time()));return result
