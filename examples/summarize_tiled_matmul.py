#!/usr/bin/env python3
"""Check paired M10 baseline/tiled observations; report median and inclusive IQR."""
import argparse
import csv
import math
import statistics
from pathlib import Path

SIZES = {'tiny': (2,3,2), 'tile15': (15,15,15), 'tile16': (16,16,16),
         'tile17': (17,17,17), 'square64': (64,64,64),
         'square128': (128,128,128), 'square256': (256,256,256),
         'square512': (512,512,512), 'tall': (257,31,65),
         'wide': (33,129,257), 'skinny': (512,17,3),
         'boundary': (129,257,127), 'tail511': (511,513,509)}
MODES = ('baseline-fresh','baseline-reuse','tiled-fresh','tiled-reuse')
TIMES = ('total_ms','prepare_ms','allocation_ms','upload_ms','encode_ms',
         'wait_ms','gpu_ms','readback_ms')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(path):
    lines = path.read_text().splitlines()
    require(lines and lines[0].startswith('# device=') and 'unavailable' not in lines[0],
            'missing device provenance')
    groups, seen = {}, set()
    for r in csv.DictReader(lines[1:]):
        mode, w, sample = r['mode'], r['workload'], int(r['sample'])
        require(mode in MODES and w in SIZES and sample >= 0, 'unknown sample/mode/workload')
        m,k,n = SIZES[w]
        require(tuple(int(r[x]) for x in ('m','k','n')) == (m,k,n), 'wrong geometry')
        key = (w,mode,sample)
        require(key not in seen, 'duplicate observation')
        seen.add(key)
        reuse = mode.endswith('-reuse')
        size = (m*k+k*n+m*n)*4
        expected = {'buffer_allocations': 0 if reuse else 3,
                    'allocated_bytes': 0 if reuse else size,
                    'retained_buffer_bytes': size if reuse else 0,
                    'uploaded_bytes': (m*k+k*n)*4,'readback_bytes': m*n*4,
                    'command_buffers': 1,'dispatches': 1}
        for field,value in expected.items():
            require(int(r[field]) == value, 'wrong '+field)
        for field in TIMES:
            value = float(r[field])
            require(math.isfinite(value) and value >= 0, 'invalid '+field)
        groups.setdefault((w,mode),[]).append(r)
    require(set(groups) == {(w,mode) for w in SIZES for mode in MODES}, 'missing group')
    counts = {len(rows) for rows in groups.values()}
    require(len(counts) == 1 and next(iter(counts)) >= 2, 'unbalanced samples')
    count = next(iter(counts))
    require(seen == {(w,mode,i) for w in SIZES for mode in MODES for i in range(count)},
            'missing matched samples')
    print(lines[0])
    print(f'{count} matched samples/mode/workload; total medians (inclusive IQR), ms.')
    print('| Workload | Baseline fresh | Baseline reuse | Tiled fresh | Tiled reuse | GPU baseline reuse | GPU tiled reuse |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for w in SIZES:
        def median(mode,field):
            return statistics.median(float(r[field]) for r in groups[w,mode])
        cells = []
        for mode in MODES:
            values = [float(r['total_ms']) for r in groups[w,mode]]
            q1,_,q3 = statistics.quantiles(values,n=4,method='inclusive')
            cells.append(f'{statistics.median(values):.3f} ({q1:.3f}–{q3:.3f})')
        cells += [f'{median(mode,"gpu_ms"):.3f}' for mode in ('baseline-reuse','tiled-reuse')]
        print(f'| {w} | '+ ' | '.join(cells)+' |')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    summarize(parser.parse_args().csv)
