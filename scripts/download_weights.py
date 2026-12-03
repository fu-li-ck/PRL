"""Download the author-trained detector state dictionaries by name or suite."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='*',help='Weight identifiers. Default: all author weights.')
    p.add_argument('--output',type=Path,default=ROOT/'weights')
    a=p.parse_args()
    manifest=json.loads((ROOT/'configs/weights.json').read_text())
    a.output.mkdir(parents=True,exist_ok=True)
    for k in a.keys or manifest:
        row=manifest[k]
        if 'upstream' in row:
            print(f"{k}: use the upstream file at {row['path']}")
            continue
        path=a.output/row['asset']
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']:
            continue
        fd,tmp=tempfile.mkstemp(dir=a.output)
        try:
            with os.fdopen(fd,'wb') as stream, urllib.request.urlopen('https://github.com/fu-li-ck/PRL/releases/download/v1.0/'+row['asset']) as response:
                import shutil
                shutil.copyfileobj(response,stream)
            if hashlib.sha256(Path(tmp).read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError(f'Checksum mismatch: {k}')
            os.replace(tmp,path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        print(path)
if __name__=='__main__':
    main()
