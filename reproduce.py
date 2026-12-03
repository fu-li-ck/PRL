"""Reproduce ordered PRL streams, fixed-feature ablations and online baselines."""
import argparse
import csv
import gzip
import hashlib
import json
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from exp.istd_benchmark.analysis_controls import BranchControls, OperatingCurves, PatchControls
from exp.istd_benchmark.prl_component_ablation_20261104 import DetectorEncoder
from exp.istd_benchmark.check_reference_density_readout import readout
from exp.model_zoo import build_model, prep_input
from exp.istd_benchmark.benchmark_controls import ABLATIONS, BASELINES, LearningControls, OnlineBaseline, seed_baseline
from exp.istd_benchmark.optimized_prl_deployment import OptimizedPRLStream
from exp.istd_benchmark.run_logit_operating_curve import ThresholdAccumulator
from exp.istd_benchmark.full_metric_tables import metrics
from thermaltta.components.infmae_features import load_infmae
from thermaltta.components.infmae_local_features import ShallowLocalEncoder

ROOT = Path(__file__).resolve().parent
SUITES = ('main24', 'irdst', 'sea', 'mwirstd', 'continual', 'irst640', 'ktb', 'sirstv2', 'size')


def config(name):
    return json.loads((ROOT / 'configs' / (name + '.json')).read_text())


def checked(path, expected):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != expected:
        raise ValueError(f'Checksum mismatch for {path}')
    return path


def load_input(args, record, field, digest, mode):
    path = args.data / record[field]
    if args.verify_images:
        checked(path, record[digest])
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def evaluate(key, spec, frames, args, encoder):
    weights = config('weights')[spec['weights']]
    path = args.weights / weights['asset'] if 'asset' in weights else ROOT / weights['path']
    checked(path, weights['sha256'])
    seed_baseline(spec['target'])
    net, kind = build_model(spec['detector'], str(path), args.device)
    net.eval()
    if args.method in BASELINES:
        handle = closing(OnlineBaseline(args.method, net, spec['detector']))
        methods = [args.method]
    else:
        handle = OptimizedPRLStream(net.requires_grad_(False), encoder, kind,
                                    spec['normalization'], capture_observations=args.ablations or args.probes or args.detector_features)
        methods = ['source', 'bn_adapt', 'paired']
    controls = LearningControls() if args.ablations else None
    accumulators = {name: ThresholdAccumulator.create(.5) for name in methods + (list(ABLATIONS) if controls else [])}
    curves = OperatingCurves() if args.curves else None
    with ExitStack() as stack:
        stream = stack.enter_context(handle)
        detector_encoder = None
        if args.detector_features:
            control_net, control_kind = build_model(spec['detector'], str(path), args.device)
            detector_encoder = stack.enter_context(closing(DetectorEncoder(control_net, control_kind, spec['normalization'], args.device)))
        patches = PatchControls(detector_encoder, args.probes)
        branches = BranchControls() if args.branches else None
        for name in [*patches.models, *(branches.models if branches else ())]:
            accumulators[name] = ThresholdAccumulator.create(.5)
        for index, record in enumerate(frames[:args.limit]):
            raw = load_input(args, record, 'path', 'sha', 'I').astype(np.float32)
            if args.method in BASELINES:
                x = prep_input(raw, kind, spec['normalization'], 0)[None].to(args.device)
                masks = {args.method: stream.mask(x, index, key, raw)}
            else:
                prediction = stream.step(raw)
                masks = {'source': prediction.source_logits > 0, 'bn_adapt': prediction.frame_logits > 0,
                         'paired': prediction.mask}
                scores = {'paired': prediction.acceptance_scores}
                if controls:
                    scores.update(controls.scores(stream, prediction))
                    masks['union'] = prediction.labels > 0
                if branches:
                    masks.update(branches.masks(raw, prediction, stream, index))
                if patches.models:
                    scores.update(patches.score(raw, prediction, stream, index))
                for name, values in scores.items():
                    masks[name] = readout(prediction.labels, prediction.ids, values, prediction.cold, 0.)
            target = load_input(args, record, 'mask', 'mask_sha', 'L') > spec.get('mask_threshold', 0)
            if curves:
                curves.update(prediction, scores, target)
            for name, mask in masks.items():
                accumulators[name].update(mask, target)
    if curves:
        curves.write(args.curves/key/'curves.json', metrics(accumulators['paired'].summary())['Pd'])
    return [dict(chain=key, method=name, frames=acc.images, **metrics(acc.summary()))
            for name, acc in accumulators.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='main24', choices=SUITES)
    parser.add_argument('--task', default='all', help='Task identifier, or all')
    parser.add_argument('--list-tasks', action='store_true')
    parser.add_argument('--data', type=Path, default=ROOT/'third_party/BasicIRSTD/datasets')
    parser.add_argument('--weights', type=Path, default=ROOT/'weights')
    parser.add_argument('--encoder', type=Path, default=ROOT/'weights/InfMAE.pth')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--method', choices=('prl', *BASELINES), default='prl')
    parser.add_argument('--ablations', action='store_true', help='Evaluate shared-feature controls alongside PRL')
    parser.add_argument('--curves', type=Path, help='Save exact component-score curves and matched-Pd controls by task')
    parser.add_argument('--branches', action='store_true', help='Run each BN branch with independent reference pairs and state')
    parser.add_argument('--probes', action='store_true', help='Compare Gaussian, Airy and finite-disk online probes')
    parser.add_argument('--detector-features', action='store_true', help='Fit PRL using frozen detector-head patch features')
    parser.add_argument('--limit', type=int, help='First N frames per task, for smoke tests')
    parser.add_argument('--output', type=Path, help='CSV destination, defaults to outputs/SUITE-METHOD.csv')
    parser.add_argument('--verify-images', action='store_true')
    args = parser.parse_args()
    if args.suite == 'main24':
        tasks, frames = config('tasks'), config('frames')
    else:
        with gzip.open(ROOT/'configs/suites'/(args.suite + '.json.gz'), 'rt') as stream:
            suite = json.load(stream)
        tasks, frames = suite['tasks'], suite['frames']
    if args.list_tasks:
        for key, spec in tasks.items():
            print(key, len(frames[spec['target']]), frames[spec['target']][0]['path'])
        return
    if args.task != 'all' and args.task not in tasks:
        parser.error('Unknown task: ' + args.task)
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if any((args.ablations, args.curves, args.probes, args.branches, args.detector_features)) and args.method != 'prl':
        parser.error('PRL controls require --method prl')
    torch.set_num_threads(1)
    encoder = None
    if args.method == 'prl':
        checkpoint = checked(args.encoder, 'c3b43293de8a4d05e7a5356edd82a63a20398cec959e41ce99a3e17d809f6021')
        encoder = ShallowLocalEncoder(load_infmae(checkpoint, ROOT/'third_party/InfMAE')).to(args.device)
    output = args.output or Path('outputs') / f'{args.suite}-{args.method}.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as stream:
        writer = None
        for key, spec in tasks.items():
            if args.task not in ('all', key):
                continue
            rows = evaluate(key, spec, frames[spec['target']], args, encoder)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print(key, rows[0]['frames'], 'frames', flush=True)


if __name__ == '__main__':
    main()
