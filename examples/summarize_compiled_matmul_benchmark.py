#!/usr/bin/env python3
"""Validate paired M8 compile/reuse observations and summarize median/IQR ms."""
import argparse
import csv
import math
import statistics
from pathlib import Path

SIZES = {'tiny': (2, 3, 2), 'tail257': (1, 17, 257),
         'rectangular': (16, 31, 19), 'square64': (64, 64, 64),
         'inner257': (31, 257, 33)}
PHASES = ('compile', 'first_execute', 'execute', 'one_shot')
TIMES = ('total_ms', 'prepare_ms', 'upload_ms', 'encode_ms', 'wait_ms',
         'gpu_ms', 'readback_ms')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(path):
    lines = path.read_text().splitlines()
    require(lines and lines[0].startswith('# device=') and
            'unavailable' not in lines[0], 'missing real device provenance')
    groups = {}
    seen = set()
    for r in csv.DictReader(lines[1:]):
        w, b, phase = r['workload'], r['backend'], r['phase']
        require(w in SIZES and b in ('cpu', 'metal') and phase in PHASES,
                'unknown workload/backend/phase')
        dims = SIZES[w]
        require(tuple(int(r[c]) for c in ('m', 'k', 'n')) == dims,
                'wrong geometry')
        batch, iteration = int(r['batch']), int(r['iteration'])
        require(batch >= 0 and iteration in
                ((-1,) if phase in ('compile', 'first_execute') else range(4)),
                'wrong sample coordinates')
        key = (w, b, phase, batch, iteration)
        require(key not in seen, 'duplicate observation')
        seen.add(key)
        m, k, n = dims
        gpu = b == 'metal' and phase != 'compile'
        expected = {'uploaded_bytes': (m*k+k*n)*4 if gpu else 0,
                    'readback_bytes': m*n*4 if gpu else 0,
                    'command_buffers': int(gpu), 'dispatches': int(gpu)}
        for field, value in expected.items():
            require(int(r[field]) == value, 'wrong ' + field)
        for field in TIMES:
            value = float(r[field])
            require(math.isfinite(value) and value >= 0, 'invalid ' + field)
            if phase == 'compile' and field != 'total_ms':
                require(value == 0, 'compile phase contains execution timing')
        groups.setdefault((w, b, phase), []).append(r)
    require(set(groups) == {(w, b, p) for w in SIZES
                            for b in ('cpu', 'metal') for p in PHASES},
            'missing group')
    counts = {len(v) for (w, b, p), v in groups.items() if p == 'compile'}
    require(len(counts) == 1 and next(iter(counts)) >= 2,
            'need balanced observations from at least two batches')
    batches = next(iter(counts))
    expected = {(w, b, p, batch, iteration) for w in SIZES
                for b in ('cpu', 'metal') for p in PHASES
                for batch in range(batches)
                for iteration in ((-1,) if p in ('compile', 'first_execute')
                                  else range(4))}
    require(seen == expected, 'missing/unpaired observations')
    print(lines[0])
    print(f'{batches} batches/workload/backend; medians (inclusive IQR), ms.')
    print('| Workload | Backend | Compile | First execute | Repeated execute | One-shot |')
    print('| --- | --- | ---: | ---: | ---: | ---: |')
    for w in SIZES:
        for b in ('cpu', 'metal'):
            cells = []
            for p in PHASES:
                data = [float(r['total_ms']) for r in groups[w, b, p]]
                q1, _, q3 = statistics.quantiles(data, n=4, method='inclusive')
                cells.append(f'{statistics.median(data):.3f} ({q1:.3f}–{q3:.3f})')
            print(f'| {w} | {b} | ' + ' | '.join(cells) + ' |')
    print('Metal GPU interval medians for repeated execution, ms: ' +
          ', '.join(f'{w}={statistics.median(float(r["gpu_ms"]) for r in groups[w, "metal", "execute"]):.3f}'
                    for w in SIZES))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    summarize(parser.parse_args().csv)
