"""Evaluate frozen source, frame BN and PRL in the registered frame order."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from exp.model_zoo import build_model
from exp.istd_benchmark.optimized_prl_deployment import OptimizedPRLStream
from exp.istd_benchmark.run_logit_operating_curve import ThresholdAccumulator
from exp.istd_benchmark.full_metric_tables import metrics
from thermaltta.components.infmae_features import load_infmae
from thermaltta.components.infmae_local_features import ShallowLocalEncoder

ROOT = Path(__file__).resolve().parent

def config(name):
    return json.loads((ROOT / 'configs' / (name + '.json')).read_text())

def checked(path, expected):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != expected:
        raise ValueError(f'Checksum mismatch for {path}')
    return path

def evaluate(key, spec, frames, args, encoder):
    weights = config('weights')[spec['weights']]
    path = args.weights / weights['asset'] if 'asset' in weights else ROOT / weights['path']
    net, kind = build_model(spec['detector'], str(checked(path, weights['sha256'])), args.device)
    net.eval().requires_grad_(False)
    accumulators = {name: ThresholdAccumulator.create(.5) for name in ('source','bn_adapt','paired')}
    with OptimizedPRLStream(net, encoder, kind, spec['normalization']) as stream:
        for record in frames[:args.limit]:
            image = args.data / record['path']
            mask = args.data / record['mask']
            if args.verify_images:
                checked(image, record['sha'])
                checked(mask, record['mask_sha'])
            with Image.open(image) as im:
                raw = np.asarray(im.convert('I'), dtype=np.float32)
            prediction = stream.step(raw)
            with Image.open(mask) as im:
                target = np.asarray(im.convert('L')) > spec.get('mask_threshold', 0)
            for name, output in zip(accumulators, (prediction.source_logits > 0, prediction.frame_logits > 0, prediction.mask)):
                accumulators[name].update(output, target)
    return [dict(chain=key, method=method, frames=acc.images, **metrics(acc.summary()))
            for method, acc in accumulators.items()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', default='all', help='A key from configs/tasks.json, or all')
    p.add_argument('--data', type=Path, default=ROOT/'third_party/BasicIRSTD/datasets')
    p.add_argument('--weights', type=Path, default=ROOT/'weights')
    p.add_argument('--encoder', type=Path, default=ROOT/'weights/InfMAE.pth')
    p.add_argument('--device', default='cpu')
    p.add_argument('--limit', type=int, help='First N frames per task, for a smoke test')
    p.add_argument('--output', type=Path, default=Path('outputs/main24.csv'))
    p.add_argument('--verify-images', action='store_true')
    args=p.parse_args()
    tasks, frames = config('tasks'), config('frames')
    if args.task != 'all' and args.task not in tasks:
        p.error('Unknown task: ' + args.task)
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    torch.set_num_threads(1)
    checkpoint = checked(args.encoder,'c3b43293de8a4d05e7a5356edd82a63a20398cec959e41ce99a3e17d809f6021')
    encoder = ShallowLocalEncoder(load_infmae(checkpoint, ROOT/'third_party/InfMAE')).to(args.device)
    rows = []
    for key,spec in tasks.items():
        if args.task in ('all',key):
            rows.extend(evaluate(key,spec,frames[spec['target']],args,encoder))
            print(key, rows[-1], flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main()
