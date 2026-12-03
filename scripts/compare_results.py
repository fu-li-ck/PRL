"""Compare complete main benchmark tasks, using raw (unscaled) metric units."""
import argparse
import csv
from pathlib import Path
from statistics import mean

METRICS=('IoU','nIoU','hIoU','Pd','Fa','FT')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    a=p.parse_args()
    configs=Path(__file__).resolve().parents[1]
    import json
    tasks=json.loads((configs/'configs/tasks.json').read_text())
    frames=json.loads((configs/'configs/frames.json').read_text())
    with (configs/'reference/main24.csv').open() as f:
        reference={(r['chain'],r['method']):r for r in csv.DictReader(f)}
    with a.results.open() as f:
        rows=list(csv.DictReader(f))
    differences={}
    seen=set()
    for r in rows:
        k=(r['chain'],r['method'])
        if k in seen or int(r['frames']) != len(frames[tasks[k[0]]['target']]):
            raise ValueError(f'Duplicate or partial task: {k}')
        seen.add(k)
        diffs={m:float(r[m])-float(reference[k][m]) for m in METRICS}
        differences.setdefault(k[1],[]).append(diffs)
        print(k, diffs)
    for method, group in differences.items():
        print(method, f'{len(group)} tasks', {m:mean(row[m] for row in group) for m in METRICS})
if __name__=='__main__':
    main()
