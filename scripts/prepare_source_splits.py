"""Create the paper source-training views of the original BasicIRSTD datasets."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'third_party/BasicIRSTD/datasets')
    a = p.parse_args()
    for spec in sorted((ROOT/'configs/training').glob('*-SV*')):
        source = a.data/spec.name.split('-SV')[0]
        dest = a.data/spec.name
        dest.mkdir(exist_ok=True)
        for sub in ('images', 'masks'):
            expected = (source/sub).resolve(strict=True)
            link = dest/sub
            if not link.exists():
                link.symlink_to(expected, target_is_directory=True)
        for original in spec.iterdir():
            copy = dest/original.name if original.suffix == '.json' else dest/'img_idx'/original.name
            copy.parent.mkdir(exist_ok=True)
            if not copy.exists():
                shutil.copyfile(original, copy)
        print(dest)


if __name__ == '__main__':
    main()
