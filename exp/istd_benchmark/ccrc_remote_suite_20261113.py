from __future__ import annotations

import json

import time

from pathlib import Path

import numpy as np

from PIL import Image

import torch

from exp import model_zoo

from exp.istd_benchmark.recent_sfda_preflight_20261112 import atomic_json

def load(path):
    return json.loads(Path(path).read_text())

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
