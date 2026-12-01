#!/usr/bin/env python3
"""Validate matched M9 execution sweep observations; report median and IQR ms."""
import argparse
import csv
import math
import statistics
from pathlib import Path

SIZES = {'square64': (64, 64, 64), 'square128': (128, 128, 128),
         'square256': (256, 256, 256), 'square512': (512, 512, 512),
         'tall': (257, 31, 65), 'wide': (33, 129, 257),
         'skinny': (512, 17, 3), 'boundary': (129, 257, 127)}
TIMES = ('total_ms', 'prepare_ms', 'allocation_ms', 'upload_ms', 'encode_ms',
         'wait_ms', 'gpu_ms', 'readback_ms')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(path):
    lines = path.read_text().splitlines()
    require(lines and lines[0].startswith('# device=') and 'unavailable' not in lines[0],
            'missing device provenance')
    groups = {}
    seen = set()
    modes = set()
    for r in csv.DictReader(lines[1:]):
        w, mode, sample = r['workload'], r['mode'], int(r['sample'])
        require(w in SIZES and mode in ('cpu', 'metal-fresh', 'metal-reuse') and sample >= 0,
                'invalid sample/workload/mode')
        m, k, n = SIZES[w]
        require(tuple(int(r[x]) for x in ('m', 'k', 'n')) == (m, k, n), 'wrong geometry')
        key = (w, mode, sample)
        require(key not in seen, 'duplicate observation')
        seen.add(key)
        modes.add(mode)
        gpu = mode != 'cpu'
        allocation = mode == 'metal-fresh'
        total_bytes = (m*k + k*n + m*n)*4
        fields = {'buffer_allocations': 3 if allocation else 0,
                  'allocated_bytes': total_bytes if allocation else 0,
                  'retained_buffer_bytes': total_bytes if mode == 'metal-reuse' else 0,
                  'uploaded_bytes': (m*k + k*n)*4 if gpu else 0,
                  'readback_bytes': m*n*4 if gpu else 0,
                  'command_buffers': int(gpu), 'dispatches': int(gpu)}
        for name, value in fields.items():
            require(int(r[name]) == value, 'wrong '+name)
        for name in TIMES:
            value = float(r[name])
            require(math.isfinite(value) and value >= 0, 'invalid '+name)
        groups.setdefault((w, mode), []).append(r)
    require(modes in ({'cpu', 'metal-fresh'}, {'cpu', 'metal-fresh', 'metal-reuse'}), 'incomplete modes')
    counts = {len(v) for v in groups.values()}
    require(len(counts) == 1 and next(iter(counts)) >= 2, 'unbalanced samples')
    samples = next(iter(counts))
    require(seen == {(w, mode, i) for w in SIZES for mode in modes for i in range(samples)},
            'missing matched samples')
    print(lines[0])
    print(f'{samples} samples per mode/workload; ms; total median (inclusive IQR); phase medians.')
    print('| Workload | Mode | Total | Allocate | Upload | Encode | Wait | GPU interval | Readback |')
    print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for w in SIZES:
        for mode in ('cpu', 'metal-fresh', 'metal-reuse'):
            if mode not in modes:
                continue
            data = groups[w, mode]
            def median(name):
                return statistics.median(float(r[name]) for r in data)
            q1, _, q3 = statistics.quantiles([float(r['total_ms']) for r in data], n=4, method='inclusive')
            cells = [f'{median("total_ms"):.3f} ({q1:.3f}–{q3:.3f})']
            cells += [f'{median(x):.3f}' for x in ('allocation_ms', 'upload_ms', 'encode_ms', 'wait_ms', 'gpu_ms', 'readback_ms')]
            print(f'| {w} | {mode} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='+')
    for path in parser.parse_args().csv:
        summarize(path)
