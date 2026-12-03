"""Run an offline source-free reference on a main benchmark task (CUDA)."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from reproduce import ROOT, config, checked
from exp.istd_benchmark import ccrc_remote_suite_20261113_fast as ccrc
from exp.istd_benchmark import snd_suite_20261113_fixed as snd
from exp.istd_benchmark import run_sfda_v3_faithful as sfda


def write_manifest(path, data):
    content = json.dumps(data, sort_keys=True, indent=2).encode()
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f'Output directory already contains a different plan: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('ccrc', 'snd', 'irstd_sfda'), required=True)
    parser.add_argument('--task', choices=list(config('tasks')), required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=ROOT/'weights')
    parser.add_argument('--output', type=Path, default=Path('outputs/offline'))
    parser.add_argument('--prepare-only', action='store_true', help='Validate inputs and build the task plan')
    parser.add_argument('--smoke', action='store_true', help='Short CUDA pipeline test')
    args = parser.parse_args()
    root = args.data.resolve()
    spec = config('tasks')[args.task]
    weight = config('weights')[spec['weights']]
    path = args.weights/weight['asset'] if 'asset' in weight else ROOT/weight['path']
    checked(path, weight['sha256'])
    records = config('frames')[spec['target']]
    dataset = Path(records[0]['path']).parts[0]
    train = ROOT/'configs/training'/f'train_{dataset}.txt'
    train_images = [dict(name=name, image=str(root/dataset/'images'/(name+'.png')))
                    for name in train.read_text().split()]
    for record in train_images:
        if not Path(record['image']).is_file():
            raise FileNotFoundError(record['image'])
    frames = [dict(name=Path(r['path']).stem, image=str(checked(root/r['path'], r['sha'])),
                   mask=str(checked(root/r['mask'], r['mask_sha'])), mask_threshold=0) for r in records]
    if {r['name'] for r in train_images} & {r['name'] for r in frames}:
        raise ValueError('Offline adaptation and evaluation sets overlap')
    outputs = args.output.resolve()/args.method/args.task
    protocol = outputs/'protocol.json'
    protocol_sha = write_manifest(protocol, dict(data_root=str(root), dataset=dataset))
    task = dict(key=args.task, method=args.method, suite='main', adaptation_protocol='disjoint target train/test',
                data=dict(model=spec['detector'], checkpoint=str(path.resolve()), checkpoint_sha=weight['sha256'],
                          preprocessing=spec['normalization'], protocol=str(protocol), protocol_sha=protocol_sha),
                train_images=train_images, frames=frames, patch=256, batch=16, epochs=500, gpu=0,
                train_manifest=str(train), train_sha=hashlib.sha256(train.read_bytes()).hexdigest(),
                target_norm=sfda.TARGET_NORM[dataset])
    task_path = outputs/'task.json'
    digest = write_manifest(task_path, task)
    job = dict(id=args.task, suite='main', task_path=str(task_path), task_sha=digest)
    write_manifest(outputs/'PLAN.json', dict(jobs=[job], code_sha={}))
    write_manifest(outputs/'plan.json', dict(protocol=task['adaptation_protocol']))
    if args.prepare_only:
        print(task_path, len(train_images), 'unlabeled training images,', len(frames), 'evaluation images')
        return
    if not torch.cuda.is_available():
        parser.error('Offline training requires CUDA. --prepare-only works on CPU.')
    if args.method == 'irstd_sfda':
        sfda.ROOT = outputs
        sfda.run_task(task, smoke=args.smoke)
    else:
        module = ccrc if args.method == 'ccrc' else snd
        module.OUT = outputs
        module.run_job(job, 0, smoke=args.smoke)


if __name__ == '__main__':
    main()
