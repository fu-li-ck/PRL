from __future__ import annotations

import copy

import fcntl

import json

import random

import sys

import time

from pathlib import Path

import numpy as np

from PIL import Image

import torch

from exp import model_zoo

from exp.istd_benchmark.recent_sfda_preflight_20261112 import atomic_json

from exp.istd_benchmark.run_ccrc_20261112 import LogitModel, save_checkpoint, sha, snapshot, restore, update

OUT = Path('results/sfda_remote_20261113')

METHOD = 'ccrc_miccai2025_paper_port'

def load(path):
    return json.loads(Path(path).read_text())

class ImagePool:
    """Training has image paths only; annotations are confined to evaluate()."""
    def __init__(self, task):
        self.task = task
        self.kind = model_zoo.kind_of(task['data']['model'])
        # Identical released appearance transforms to the completed CCRC runs.
        from exp.istd_benchmark.recent_sfda_preflight_20261112 import definitions
        import cv2
        scope = dict(np=np, random=random, cv2=cv2)
        definitions('third_party/SFDA-CCRC/dataloaders/custom_transforms.py',
                    ['add_salt_pepper_noise','adjust_light','eraser'], scope)
        self.transforms = [scope[name]() for name in ['add_salt_pepper_noise','adjust_light','eraser']]
    def __len__(self):
        return len(self.task['train_images'])
    def sample(self, index):
        record = self.task['train_images'][index]
        if set(record) != {'name', 'image'}:
            raise RuntimeError('Training records must not contain annotation paths')
        with Image.open(record['image']) as image:
            raw = np.asarray(image.convert('L')).copy()
        patch = 256
        raw = np.pad(raw, ((0,max(0,patch-raw.shape[0])),(0,max(0,patch-raw.shape[1]))))
        y,x = random.randrange(raw.shape[0]-patch+1),random.randrange(raw.shape[1]-patch+1)
        raw = raw[y:y+patch,x:x+patch].copy()
        sample = dict(image=np.repeat(raw[...,None],3,axis=2),label=None,img_name=record['name'])
        for transform in self.transforms:
            sample = transform(sample)
        norm = self.task['data']['preprocessing']
        return (model_zoo.prep_input(raw,self.kind,norm,0),
                model_zoo.prep_input(sample['image'][...,0],self.kind,norm,0))

def evaluate(teacher, task, folder, guard, smoke):
    from exp.istd_benchmark.run_logit_operating_curve import ThresholdAccumulator
    from exp.istd_benchmark.full_metric_tables import metrics
    teacher.eval()
    accumulator = ThresholdAccumulator.create(0.)
    records = task['frames'][:2] if smoke else task['frames']
    scores = folder / 'predictions'
    scores.mkdir(exist_ok=True)
    kind = model_zoo.kind_of(task['data']['model'])
    for index, record in enumerate(records):
        guard()
        if 'npz' in record:
            with np.load(record['npz'],allow_pickle=False) as data:
                raw,target = data['raw'].copy(),data['target'].astype(bool)
        else:
            with Image.open(record['image']) as image:
                raw = np.asarray(image.convert('L')).copy()
            with Image.open(record['mask']) as image:
                target = np.asarray(image.convert('L')) > record['mask_threshold']
        if raw.shape != target.shape:
            raise RuntimeError('Evaluation image/mask geometry mismatch')
        image = model_zoo.prep_input(raw.astype('uint8'),kind,task['data']['preprocessing'],0)[None].cuda()
        with torch.no_grad():
            score = teacher(image)[0,0,:raw.shape[0],:raw.shape[1]].cpu().numpy()
        if not np.isfinite(score).all():
            raise RuntimeError('Nonfinite evaluation logits')
        accumulator.update(score,target)
        np.savez_compressed(scores/f'{index:05d}.npz',score=score)
        atomic_json(folder/'STATUS.json',dict(state='evaluating',evaluated=index+1,total=len(records),updated_unix=time.time()))
    return dict(n=len(records),metrics=metrics(accumulator.summary()))

def run_job(job, gpu, smoke=False):
    plan = load(OUT/'PLAN.json')
    assert all(sha(file)==digest for file,digest in plan['code_sha'].items())
    assert sha(job['task_path'])==job['task_sha']
    task = load(job['task_path'])
    assert sha(task['data']['checkpoint'])==task['data']['checkpoint_sha']
    folder = OUT/('smoke' if smoke else 'runs')/job['id']
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    guard = lambda: None
    guard()
    dataset=ImagePool(task)
    with (folder/'job.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        student=LogitModel(model_zoo.build_model(task['data']['model'],task['data']['checkpoint'],'cuda:0')[0]).train()
        teacher=LogitModel(model_zoo.build_model(task['data']['model'],task['data']['checkpoint'],'cuda:0')[0]).train().requires_grad_(False)
        optimizer=torch.optim.Adam(student.parameters(),lr=5e-6,betas=(.9,.99))
        contract=dict(plan_sha=sha(OUT/'PLAN.json'),task_sha=job['task_sha'],job_id=job['id'],smoke=smoke)
        checkpoint=folder/'resume.pt'
        progress=dict(epoch=0,cursor=0,permutation=None,step=0)
        if checkpoint.exists() and not smoke:
            state=torch.load(checkpoint,map_location='cuda:0',weights_only=False)
            if state['contract']!=contract:raise RuntimeError('Resume identity mismatch')
            progress=restore(state,student,teacher,optimizer)
        durations=[];losses=[];delta=None
        while progress['epoch']<20:
            if progress['permutation'] is None:
                progress.update(permutation=np.random.permutation(len(dataset)).tolist(),cursor=0)
            if progress['cursor']+4>len(dataset):
                progress.update(epoch=progress['epoch']+1,cursor=0,permutation=None)
                for group in optimizer.param_groups:group['lr']=5e-6*.8**progress['epoch']
                save_checkpoint(checkpoint,snapshot(student,teacher,optimizer,progress,contract))
                continue
            guard();started=time.monotonic()
            indices=progress['permutation'][progress['cursor']:progress['cursor']+4]
            pairs=[dataset.sample(i) for i in indices]
            weak=torch.stack([p[0] for p in pairs]).cuda();strong=torch.stack([p[1] for p in pairs]).cuda()
            values=update(student,teacher,optimizer,weak,strong)
            progress.update(cursor=progress['cursor']+4,step=progress['step']+1)
            torch.cuda.synchronize();durations.append(time.monotonic()-started);losses.append(values)
            atomic_json(folder/'STATUS.json',dict(state='training',epoch=progress['epoch'],step=progress['step'],
                images_in_epoch=progress['cursor'],total_images=len(dataset),losses=values,updated_unix=time.time()))
            if progress['step']%10==0 or (smoke and progress['step']==1):
                save_checkpoint(checkpoint,snapshot(student,teacher,optimizer,progress,contract))
            if smoke and progress['step']==2:
                expected=copy.deepcopy(dict(student=student.state_dict(),teacher=teacher.state_dict()))
                state=torch.load(checkpoint,map_location='cuda:0',weights_only=False)
                restore(state,student,teacher,optimizer)
                pairs2=[dataset.sample(i) for i in indices]
                weak2=torch.stack([p[0] for p in pairs2]).cuda();strong2=torch.stack([p[1] for p in pairs2]).cuda()
                assert torch.equal(weak,weak2) and torch.equal(strong,strong2),'Sampling RNG not restored'
                update(student,teacher,optimizer,weak2,strong2)
                delta=max(float((v.double()-expected[label][k].double()).abs().max())
                          for label,net in [('student',student),('teacher',teacher)] for k,v in net.state_dict().items())
                if delta>1e-5:raise RuntimeError(f'Resume mismatch {delta}')
                break
            guard()
            
        save_checkpoint(checkpoint,snapshot(student,teacher,optimizer,progress,contract))
        save_checkpoint(folder/'final_teacher.pt',teacher.state_dict())
        evaluated=evaluate(teacher,task,folder,guard,smoke)
        result=dict(complete=True,job_id=job['id'],suite=job['suite'],key=task['key'],method=METHOD,smoke=smoke,
            contract=contract,source_checkpoint_sha=task['data']['checkpoint_sha'],progress=progress,evaluation=evaluated,
            adaptation_protocol=task['adaptation_protocol'],training_labels_accessed=False,
            mean_training_step_seconds=sum(durations)/len(durations) if durations else None,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),updated_unix=time.time(),
            environment=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__))
        if smoke:result.update(losses=losses,checkpoint_replay_max_difference=delta)
        atomic_json(folder/'result.json',result)
        atomic_json(folder/'STATUS.json',dict(state='complete',job_id=job['id'],updated_unix=time.time()))
        return result
