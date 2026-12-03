from __future__ import annotations

import os

import random

import time

from pathlib import Path

import numpy as np

import torch

from torch.utils.data import DataLoader

from exp import model_zoo

from exp.istd_benchmark.add_domain_baselines import read, sha, write

from exp.istd_benchmark.run_common_sfda_v2 import released_definitions, _set_mode

from exp.istd_benchmark.sfda_mda_compat import MDA

ROOT = Path('results/common_sfda_v3')

TARGET_NORM = {
    'NUAA-SIRST': {'mean': 101.06385040283203, 'std': 34.619606018066406},
    'NUDT-SIRST': {'mean': 107.80905151367188, 'std': 33.02274703979492},
    'IRSTD-1K':   {'mean': 87.4661865234375,   'std': 39.71953201293945},
}

class TrainImages(torch.utils.data.Dataset):
    from PIL import Image as _PIL

    def __init__(self, task, pseudo=None):
        from PIL import Image
        protocol = read(task['data']['protocol'])
        self.folder = Path(protocol['data_root']) / protocol['dataset'] / 'images'
        self.names = Path(task['train_manifest']).read_text().splitlines()
        self.norm = task['target_norm']  # use TARGET stats, not source
        self.kind = model_zoo.kind_of(task['data']['model'])
        self.patch = task['patch']
        self.pseudo = pseudo
        self._Image = Image
        self.strong = released_definitions(
            'third_party/SFDA-CBMT/dataloaders/custom_transforms.py',
            ['add_salt_pepper_noise', 'adjust_light', 'eraser'])

    def __len__(self): return len(self.names)

    def raw(self, i):
        with self._Image.open(self.folder / (self.names[i] + '.png')) as im:
            return np.asarray(im.convert('L')).copy()

    def normalize(self, raw):
        return model_zoo.prep_input(raw, self.kind, self.norm, 0)

    def __getitem__(self, i):
        raw = self.raw(i); h, w = raw.shape; s = self.patch
        raw = np.pad(raw, ((0, max(0, s - h)), (0, max(0, s - w))))
        mask = None if self.pseudo is None else np.pad(
            self.pseudo[i], ((0, max(0, s - h)), (0, max(0, s - w))))
        while True:
            y = random.randint(0, raw.shape[0] - s); x = random.randint(0, raw.shape[1] - s)
            if mask is None or random.random() > .5 or mask[y:y + s, x:x + s].any(): break
        patch = raw[y:y + s, x:x + s].copy()
        if mask is not None:
            mask = mask[y:y + s, x:x + s].copy()
            for axis in [0, 1]:
                if random.random() < .5: patch = np.flip(patch, axis); mask = np.flip(mask, axis)
            if random.random() < .5: patch = patch.T; mask = mask.T
            return self.normalize(np.ascontiguousarray(patch)), torch.from_numpy(
                np.ascontiguousarray(mask[None])).float()
        weak = self.normalize(patch.copy())
        sample = dict(image=np.repeat(patch[..., None], 3, axis=2), label=None, img_name=self.names[i])
        for name in ['add_salt_pepper_noise', 'adjust_light', 'eraser']:
            if sample['image'].ndim == 2: sample['image'] = sample['image'][..., None]
            sample = self.strong[name]()(sample)
        return weak, self.normalize(sample['image'][..., 0]), i

def evaluate(net, task, folder, smoke=False):
    from exp.istd_benchmark.run_ccrc_20261112 import LogitModel
    from exp.istd_benchmark.ccrc_remote_suite_20261113 import evaluate as evaluate_logits
    _set_mode(net, 'test')
    data = {**task['data'], 'preprocessing': task['target_norm']}
    result = evaluate_logits(LogitModel(net), {**task, 'data':data}, folder, lambda:None, smoke)
    return result['metrics']

def run_task(task, smoke=False):
    folder = ROOT / ('smoke' if smoke else 'runs') / task['key'] / task['method']
    folder.mkdir(parents=True, exist_ok=False)
    status = ROOT / f"status_gpu{task['gpu']}.json"
    torch.set_num_threads(1); random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    assert sha(task['data']['checkpoint']) == task['data']['checkpoint_sha']
    assert sha(task['data']['protocol']) == task['data']['protocol_sha']
    assert sha(task['train_manifest']) == task['train_sha']
    dataset = TrainImages(task)
    assert not set(dataset.names).intersection(f['name'] for f in task['frames'])
    if smoke: dataset.names = dataset.names[:16]
    net = model_zoo.build_model(task['data']['model'], task['data']['checkpoint'], 'cuda:0')[0]
    pseudo_summary = []
    net.eval()
    with torch.no_grad():
        for i in range(len(dataset)):
            raw = dataset.raw(i); h, w = raw.shape
            probability = net(dataset.normalize(raw)[None].cuda())[0, 0, :h, :w]
            before = (probability.cpu().numpy() > .5).astype(np.uint8) * 255
            after = MDA(raw, before, size=(40, 40), signed_intensity=True)
            np.savez_compressed(folder / f'pseudo_{i:04d}.npz', mask=after)
            pseudo_summary.append(dict(name=dataset.names[i], before=int((before > 0).sum()),
                                       after=int((after > 0).sum()), pixels=h * w))
            if (i + 1) % 50 == 0: print(task['key'], 'initial', i + 1, flush=True)
    write(folder / 'initial.json', dict(pseudo=pseudo_summary))
    masks = []
    for i in range(len(dataset)):
        with np.load(folder / f'pseudo_{i:04d}.npz') as z: masks.append((z['mask'] > 0).astype(np.float32))
    dataset.pseudo = masks; _set_mode(net, 'train')
    scope = released_definitions('third_party/IRSTD-SFDA/loss.py',
          ['extract_region', 'SoftlossFUN', 'custom_cos_function', 'RustIoULoss2'])
    criterion = scope['RustIoULoss2']()
    optimizer = torch.optim.Adagrad(net.parameters(), lr=.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=task['epochs'], eta_min=1e-5)
    loader = DataLoader(dataset, batch_size=task['batch'], shuffle=True, num_workers=0, drop_last=True)
    history = []; start = time.time()
    for epoch in range(1, (1 if smoke else task['epochs']) + 1):
        net.train(); losses = []
        for step, batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            image, mask = batch; loss = criterion(net(image.cuda()), mask.cuda())
            if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
            loss.backward(); optimizer.step()
            losses.append(loss.item())
            write(status, dict(state='training', key=task['key'], method=task['method'], epoch=epoch,
                               epochs=task['epochs'], step=step + 1, steps=len(loader), pid=os.getpid()))
            if smoke: break
        scheduler.step()
        row = dict(epoch=epoch, loss=float(np.mean(losses)), seconds=time.time() - start)
        history.append(row); write(folder / 'training.json', history)
        print(task['key'], row, flush=True)
        if epoch % 10 == 0 or epoch == task['epochs'] or smoke:
            torch.save(dict(epoch=epoch, state_dict=net.core.state_dict(),
                            optimizer=optimizer.state_dict()), folder / 'latest.pth.tar')
    torch.save(dict(epoch=epoch, state_dict=net.core.state_dict()), folder / 'final.pth.tar')
    write(status, dict(state='evaluating', key=task['key'], method=task['method'], pid=os.getpid()))
    result = evaluate(net, task, folder, smoke)
    write(folder / 'result.json', dict(complete=not smoke, smoke=smoke, key=task['key'], method=task['method'],
        n=2 if smoke else len(task['frames']), metrics=result,
        source_checkpoint_sha=task['data']['checkpoint_sha'],
        checkpoint_sha=sha(folder / 'final.pth.tar'),
        task=task, protocol=read(ROOT / 'plan.json')['protocol']))
    del net, optimizer, loader; torch.cuda.empty_cache()
