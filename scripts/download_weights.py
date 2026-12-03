"""Download verified author-trained weights, with a chunked GitHub mirror."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = 'fu-li-ck/PRL'
PARTS_REF = '65d2d247f0adea5c4bba012a9bd654f4bc18279a'
PART_SIZE = 512 * 1024


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch_parts(row, stream):
    total = row['bytes']
    for offset in range(0, total, PART_SIZE):
        part = offset // PART_SIZE
        url = f"https://raw.githubusercontent.com/{REPO}/{PARTS_REF}/{row['asset']}/{part:03d}"
        expected = min(PART_SIZE, total - offset)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    chunk = response.read()
                if len(chunk) != expected:
                    raise OSError(f'Incomplete part {part}')
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        stream.write(chunk)


def download(row, destination, mirror):
    fd, temp = tempfile.mkstemp(dir=destination.parent)
    temp = Path(temp)
    try:
        with os.fdopen(fd, 'wb') as stream:
            if not mirror:
                url = f"https://github.com/{REPO}/releases/download/v1.0/{row['asset']}"
                try:
                    with urllib.request.urlopen(url, timeout=60) as response:
                        shutil.copyfileobj(response, stream)
                    if stream.tell() != row['bytes']:
                        raise OSError('Incomplete asset')
                except OSError:
                    stream.seek(0)
                    stream.truncate()
                    mirror = True
            if mirror:
                fetch_parts(row, stream)
        if digest(temp) != row['sha256']:
            raise ValueError(f"SHA-256 mismatch for {row['asset']}")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys', nargs='*', help='Weight IDs from configs/weights.json. Default: all author weights.')
    parser.add_argument('--output', type=Path, default=ROOT/'weights')
    parser.add_argument('--mirror', action='store_true', help='Fetch from the GitHub chunk mirror directly')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'configs/weights.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for key in args.keys or manifest:
        if key not in manifest:
            parser.error('Unknown weight: '+key)
        row = manifest[key]
        if 'upstream' in row:
            print(f"{key}: obtain from {row['upstream']} and place at {row['path']}")
            continue
        path = args.output/row['asset']
        if not path.exists() or digest(path) != row['sha256']:
            download(row, path, args.mirror)
        print(f'{key}: verified {path}')


if __name__ == '__main__':
    main()
