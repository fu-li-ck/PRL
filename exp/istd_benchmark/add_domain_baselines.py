from __future__ import annotations

import hashlib

import json

from pathlib import Path

def read(p): return json.loads(Path(p).read_text())

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n'); tmp.replace(p)
