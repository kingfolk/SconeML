#!/usr/bin/env python3
"""Summarize an alternating --compare CSV, checking workload/copy evidence."""
import argparse
import csv
import math
import statistics
from pathlib import Path

WORKLOADS = {
    'tiny': (2, 3, 1),
    'rows257': (64, 257, 2),
    'rows4097': (256, 4097, 2),
    'global65537': (1, 65537, 3),
    'columns257': (257, 64, 2),
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    args = parser.parse_args()
    lines = args.csv.read_text().splitlines()
    require(lines and lines[0].startswith('# device='), 'missing device provenance')
    rows = list(csv.DictReader(lines[1:]))
    require(rows, 'empty measurement')
    grouped = {}
    for row in rows:
        name, path = row['workload'], row['path']
        require(name in WORKLOADS and path in ('resident', 'materialized'), 'unknown workload/path')
        r, c, passes = WORKLOADS[name]
        n = r*c
        outputs = 1 if name == 'global65537' else (c if name == 'columns257' else r)
        expected = {
            'elements': n,
            'uploaded_bytes': (n+c+(n if path == 'materialized' else 0))*4,
            'readback_bytes': (outputs+(n if path == 'materialized' else 0))*4,
            'command_buffers': 1 if path == 'resident' else 2,
            'dispatches': passes+1,
        }
        for key, value in expected.items():
            require(int(row[key]) == value, f'{name}/{path}: incorrect {key}')
        for key in ('total_ms','frontend_ms','prepare_ms','upload_ms','encode_ms','wait_ms','gpu_ms','readback_ms'):
            value = float(row[key])
            require(math.isfinite(value) and value >= 0, 'invalid timing: '+key)
        grouped.setdefault((name, path), []).append(row)
    require(set(grouped) == {(w,p) for w in WORKLOADS for p in ('resident','materialized')}, 'missing comparison group')
    counts = {len(v) for v in grouped.values()}
    require(len(counts) == 1 and next(iter(counts)) >= 2, 'need balanced repeated pairs')
    count = next(iter(counts))
    for group in grouped.values():
        require(sorted(int(r['sample']) for r in group) == list(range(count)), 'missing/duplicate sample pair')
    print(lines[0])
    print(f'{count} measured pairs per workload, after one warmup per path. Times in ms; medians and interquartile ranges.')
    print('| Workload | Materialized total (IQR) | Resident total (IQR) | Median total ratio M/R | GPU interval M/R |')
    print('| --- | ---: | ---: | ---: | ---: |')
    def values(name, path, key):
        return [float(r[key]) for r in grouped[name,path]]
    def spread(name, path):
        vs = values(name,path,'total_ms')
        q1, _, q3 = statistics.quantiles(vs, n=4, method='inclusive')
        return f'{statistics.median(vs):.3f} ({q1:.3f}–{q3:.3f})'
    for name in WORKLOADS:
        m = statistics.median(values(name,'materialized','total_ms'))
        r = statistics.median(values(name,'resident','total_ms'))
        require(r > 0, 'zero resident median')
        gm = statistics.median(values(name,'materialized','gpu_ms'))
        gr = statistics.median(values(name,'resident','gpu_ms'))
        print(f'| {name} | {spread(name,"materialized")} | {spread(name,"resident")} | {m/r:.2f} | {gm:.3f} / {gr:.3f} |')

if __name__ == '__main__':
    main()
