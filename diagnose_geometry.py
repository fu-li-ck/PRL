"""Independent direction diagnostic on the first 200 ordered frames of a main task."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from reproduce import ROOT, checked, config, load_input
from exp.model_zoo import build_model
from exp.istd_benchmark.optimized_prl_deployment import OptimizedPRLStream
from exp.istd_benchmark.paired_classical_controls import inverse_action
from thermaltta.components.infmae_features import load_infmae
from thermaltta.components.infmae_local_features import ShallowLocalEncoder


def derangement(groups, seed, count):
    rng = np.random.default_rng(seed)
    order = np.arange(count)
    for indices in groups:
        if len(indices) < 2:
            continue
        perm = rng.permutation(len(indices))
        while np.any(perm == np.arange(len(indices))):
            perm = rng.permutation(len(indices))
        order[indices] = indices[perm]
    return order


def freeze(learner, tags):
    pos, bg = learner.data
    n = len(bg)
    assert n == len(tags) == 128 and tags[0, 0] >= 96
    groups = [np.flatnonzero((tags[:, 0] == frame) & (tags[:, 1] == family))
              for frame in np.unique(tags[:, 0]) for family in (0, 1)]
    scale = learner.whitening
    delta = (pos - bg).mean(0) / scale
    centered = (bg - bg.mean(0)) / scale
    directions = []
    for seed in (-1, 0, 1, 2):
        order = np.arange(n) if seed < 0 else derangement(groups, seed, n)
        x = np.concatenate([(pos - bg[order])/scale, np.sqrt(2)*centered]) / np.sqrt(n)
        w = inverse_action(x, learner.ridge, delta)
        directions.append(w / (w @ delta) / scale)
    return (pos.mean(0) + bg.mean(0))/2, np.stack(directions)


def run(key, spec, frames, encoder, args):
    w = config('weights')[spec['weights']]
    path = args.weights/w['asset'] if 'asset' in w else ROOT/w['path']
    net, kind = build_model(spec['detector'], str(checked(path, w['sha256'])), args.device)
    calibration_x, calibration_y = [], []
    tags = np.empty((0, 2), dtype=int)
    states, candidates = [], []
    with OptimizedPRLStream(net.eval().requires_grad_(False), encoder, kind, spec['normalization'],
                            capture_observations=True) as stream:
        for index, record in enumerate(frames[:200]):
            raw = load_input(args, record, 'path', 'sha', 'I').astype(np.float32)
            prediction = stream.step(raw)
            query, modified, _ = stream.last_observations
            family = np.arange(len(modified)) >= stream.global_pair_count
            tags = np.vstack((tags, np.column_stack((np.full(len(modified), index), family))))[-128:]
            x = stream.learner.encoder.features(query) if len(query) else np.empty((0, 2304))
            mask = load_input(args, record, 'mask', 'mask_sha', 'L') > 0
            y = np.isin(prediction.ids, np.unique(prediction.labels[mask]))
            if index < 96:
                calibration_x.append(x)
                calibration_y.append(y)
                if index == 95:
                    early, truth = np.concatenate(calibration_x), np.concatenate(calibration_y)
                    if min(truth.sum(), (~truth).sum()) < 5:
                        raise ValueError(f'{key}: insufficient calibration examples')
                    axis = early[truth].mean(0) - early[~truth].mean(0)
                    axis /= np.linalg.norm(axis)
            if 112 <= index < 200 and index % 16 < 8:
                scores = (x - center) @ directions.T
                for cid, label, values, axis_score in zip(prediction.ids, y, scores, x @ axis):
                    candidates.append(dict(block=index//16-1, frame=index, id=int(cid), positive=bool(label),
                                           scores=values.tolist(), independent_direction_score=float(axis_score)))
            if 111 <= index <= 191 and index % 16 == 15:
                center, directions = freeze(stream.learner, tags)
                alignment = directions @ axis / np.linalg.norm(directions, axis=1)
                states.append(dict(block=index//16, alignment=alignment.tolist(),
                                   alignment_gain=float(alignment[0]-alignment[1:].mean())))
    y = [r['positive'] for r in candidates]
    scores = np.array([r['scores'] for r in candidates])
    return dict(task=key, states=states, candidates=candidates,
                future_axis_auroc=roc_auc_score(y, [r['independent_direction_score'] for r in candidates]),
                future_auroc=[roc_auc_score(y, v) for v in scores.T])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    tasks = config('tasks')
    p.add_argument('--task', choices=['all', *tasks], default='all')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--weights', type=Path, default=ROOT/'weights')
    p.add_argument('--encoder', type=Path, default=ROOT/'weights/InfMAE.pth')
    p.add_argument('--device', default='cpu')
    p.add_argument('--verify-images', action='store_true')
    p.add_argument('--output', type=Path, default=Path('outputs/geometry'))
    args = p.parse_args()
    torch.set_num_threads(1)
    enc_path = checked(args.encoder, 'c3b43293de8a4d05e7a5356edd82a63a20398cec959e41ce99a3e17d809f6021')
    encoder = ShallowLocalEncoder(load_infmae(enc_path, ROOT/'third_party/InfMAE')).to(args.device)
    frames = config('frames')
    args.output.mkdir(parents=True, exist_ok=True)
    for key, spec in tasks.items():
        if args.task in ('all', key):
            result = run(key, spec, frames[spec['target']], encoder, args)
            (args.output/(key+'.json')).write_text(json.dumps(result, allow_nan=False))
            print(key, result['future_axis_auroc'], flush=True)


if __name__ == '__main__':
    main()
