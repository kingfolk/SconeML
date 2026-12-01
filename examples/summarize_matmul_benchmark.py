#!/usr/bin/env python3
"""Validate CPU/Metal matmul baseline evidence and print median/IQR times."""
import argparse
import csv
import math
import statistics
from pathlib import Path

SIZES={'tiny':(2,3,2),'tail257':(1,17,257),'rectangular':(16,31,19),'square64':(64,64,64),'inner257':(31,257,33)}
def require(ok,message):
    if not ok:raise ValueError(message)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('csv',type=Path);args=parser.parse_args()
    lines=args.csv.read_text().splitlines();require(lines and lines[0].startswith('# device='),'missing device provenance')
    rows=list(csv.DictReader(lines[1:]));groups={}
    for row in rows:
        name,backend=row['workload'],row['backend'];require(name in SIZES and backend in ('cpu','metal'),'unknown workload/backend')
        m,k,n=SIZES[name]
        require(tuple(int(row[c]) for c in ('m','k','n'))==(m,k,n),'wrong geometry')
        gpu=backend=='metal'
        expected={'uploaded_bytes':(m*k+k*n)*4 if gpu else 0,'readback_bytes':m*n*4 if gpu else 0,'command_buffers':int(gpu),'dispatches':int(gpu)}
        for key,value in expected.items():require(int(row[key])==value,'wrong '+key)
        for key in ('total_ms','prepare_ms','upload_ms','encode_ms','wait_ms','gpu_ms','readback_ms'):
            value=float(row[key]);require(math.isfinite(value) and value>=0,'invalid '+key)
        groups.setdefault((name,backend),[]).append(row)
    require(set(groups)=={(w,b) for w in SIZES for b in ('cpu','metal')},'missing group')
    counts={len(group) for group in groups.values()};require(len(counts)==1 and next(iter(counts))>=2,'unbalanced samples')
    count=next(iter(counts))
    for group in groups.values():require(sorted(int(row['sample']) for row in group)==list(range(count)),'missing or duplicate sample')
    print(lines[0]);print(f'{count} measured pairs after one warmup per backend/workload. One-shot whole-call ms, medians (IQR).')
    print('| Workload | M,K,N | CPU total | Metal total | Metal GPU interval |')
    print('| --- | --- | ---: | ---: | ---: |')
    def values(name,backend,key):return [float(row[key]) for row in groups[name,backend]]
    def spread(name,backend):
        data=values(name,backend,'total_ms');q1,_,q3=statistics.quantiles(data,n=4,method='inclusive')
        return f'{statistics.median(data):.3f} ({q1:.3f}–{q3:.3f})'
    for name,dims in SIZES.items():
        gpu=statistics.median(values(name,'metal','gpu_ms'))
        print(f'| {name} | {",".join(map(str,dims))} | {spread(name,"cpu")} | {spread(name,"metal")} | {gpu:.3f} |')
if __name__=='__main__':main()
