#!/usr/bin/env python3
"""Validate same-run materialized/resident samples and report inclusive IQR."""
import argparse
import csv
import math
import statistics
from pathlib import Path
SIZES={'tiny':(2,3,4),'tile17':(17,19,23),'square64':(64,64,64),'square128':(128,128,128),'square256':(256,256,256),'wide257':(2,17,257),'tall':(129,31,17),'skinny':(257,17,3)}
MODES=('materialized-baseline','resident-baseline','materialized-tiled','resident-tiled')
def require(ok,message):
    if not ok:raise ValueError(message)
def summarize(path):
    lines=path.read_text().splitlines();require(lines and lines[0].startswith('# device=') and 'unavailable' not in lines[0],'missing device provenance')
    groups={};seen=set()
    for r in csv.DictReader(lines[1:]):
        w,mode,sample=r['workload'],r['mode'],int(r['sample']);require(w in SIZES and mode in MODES and sample>=0,'unknown observation')
        m,k,n=SIZES[w];require(tuple(int(r[x]) for x in ('m','k','n'))==(m,k,n),'wrong geometry')
        key=(w,mode,sample);require(key not in seen,'duplicate sample');seen.add(key)
        resident=mode.startswith('resident-');parts=n;passes=0;scratch=0
        while True:
            parts=(parts+255)//256;passes+=1
            if parts==1:break
            scratch+=m*parts
        up=4*(m*k+k*n+n+(0 if resident else 2*m*n));read=4*(m if resident else 2*m*n+m)
        for field,value in {'uploaded_bytes':up,'readback_bytes':read,'commands':1 if resident else 3,'dispatches':2+passes}.items():require(int(r[field])==value,'wrong '+field)
        if resident:
            require(int(r['buffer_allocations'])==6+passes-1,'wrong allocations')
            require(int(r['allocated_bytes'])==4*(m*k+k*n+n+2*m*n+m+scratch),'wrong allocated bytes')
        else:require(r['buffer_allocations']==r['allocated_bytes']=='NA','unmeasured allocation counters must be NA')
        for field in ('total_ms','prepare_ms','upload_ms','encode_ms','wait_ms','gpu_ms','readback_ms'):
            v=float(r[field]);require(math.isfinite(v) and v>=0,'invalid '+field)
        groups.setdefault((w,mode),[]).append(float(r['total_ms']))
    require(set(groups)=={(w,m) for w in SIZES for m in MODES},'missing group')
    counts={len(v) for v in groups.values()};require(len(counts)==1 and next(iter(counts))>=2,'unbalanced samples');count=next(iter(counts))
    require(seen=={(w,m,s) for w in SIZES for m in MODES for s in range(count)},'missing matched sample')
    print(lines[0]);print(f'{count} matched samples/mode/workload; whole-call median (inclusive IQR), ms.')
    print('| Workload | Materialized baseline | Resident baseline | Materialized tiled | Resident tiled |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for w in SIZES:
        cells=[]
        for mode in MODES:
            v=groups[w,mode];q1,_,q3=statistics.quantiles(v,n=4,method='inclusive');cells.append(f'{statistics.median(v):.3f} ({q1:.3f}–{q3:.3f})')
        print('| '+w+' | '+' | '.join(cells)+' |')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);summarize(p.parse_args().csv)
