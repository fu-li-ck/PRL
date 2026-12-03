"""Train the ACM source models used for the size and scene transfer experiments."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain', choices=('small', 'medium', 'large', 'sky', 'water'), required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data', type=Path, required=True, help='NUDT-SIRST folder for size, open-sirst-v2 folder for scene')
    p.add_argument('--output', type=Path, default=Path('outputs/training'))
    p.add_argument('--gpu-index', type=int, default=0)
    a = p.parse_args()
    scene = a.domain in ('sky', 'water')
    source = ROOT/'configs/training'/((a.domain if scene else 'size')+'.json')
    plan = json.loads(source.read_text())
    out = a.output.resolve()/f'{a.domain}-{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    if not scene:
        from exp.istd_benchmark import prl_scale_transfer
        plan['seed'] = a.seed
        (out/'plan.json').write_text(json.dumps(plan))
        prl_scale_transfer.DATA = a.data.resolve()
        prl_scale_transfer.train(a.domain, out)
        return
    name = 'leave_'+a.domain
    split_dir = out/name/'img_idx'
    split_dir.mkdir(parents=True, exist_ok=True)
    for part, split in [('train', 'train'), ('validation', 'test')]:
        ids = []
        for row in plan[part]:
            stem = row['id']
            ids.append(stem)
            for key, subfolder in [('image', 'images'), ('mask', 'masks')]:
                target = (a.data/row[key]).resolve(strict=True)
                link = out/name/subfolder/(stem+'.png')
                link.parent.mkdir(exist_ok=True)
                if not link.exists():
                    link.symlink_to(target)
                elif link.resolve() != target:
                    raise ValueError(f'Existing split link differs: {link}')
        (split_dir/(split+'_'+name+'.txt')).write_text('\n'.join(ids)+'\n')
    norm = plan['normalization']
    subprocess.run([sys.executable, '-m', 'exp.istd_benchmark.train_scene_source_20261130',
                    '--dataset-dir', str(out), '--dataset-name', name, '--model', 'ACM',
                    '--output-dir', str(out/'training'), '--mean', str(norm['mean']), '--std', str(norm['std']),
                    '--patch-size','256','--batch-size','8','--workers','2','--max-epochs','800',
                    '--min-epochs','120','--eval-interval','5','--early-stop-patience','16',
                    '--min-delta','0.0005','--learning-rate','0.0005','--optimizer','Adam',
                    '--seed',str(a.seed),'--physical-gpu-index',str(a.gpu_index),'--epoch-cooldown-seconds','0',
                    '--thermal-check-interval','25'], check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
