#!/usr/bin/env python3
"""Validate exact fusion/reuse counts and paired prepared-plan observations."""
import argparse,csv,math,statistics
from pathlib import Path
SIZES={'tiny':(2,3,4),'tile17':(17,19,23),'square64':(64,64,64),'square128':(128,128,128),'square256':(256,256,256),'wide257':(2,17,257),'tall':(129,31,17),'skinny':(257,17,3)}
MODES=('none','fuse','reuse','both')
def require(ok,message):
    if not ok:raise ValueError(message)
def summarize(path):
    lines=path.read_text().splitlines();require(lines and lines[0].startswith('# device=') and 'unavailable' not in lines[0],'missing device provenance')
    seen=set();groups={};planning={}
    for r in csv.DictReader(lines[1:]):
        w,mode,sample=r['workload'],r['mode'],int(r['sample']);require(w in SIZES and mode in MODES and sample>=0,'unknown observation')
        m,k,n=SIZES[w];require(tuple(int(r[x]) for x in ('m','k','n'))==(m,k,n),'wrong geometry')
        key=(w,mode,sample);require(key not in seen,'duplicate observation');seen.add(key)
        fused=mode in ('fuse','both');reuse=mode in ('reuse','both');parts=n;passes=0;scratch=0
        while True:
            parts=(parts+255)//256;passes+=1
            if parts==1:break
            scratch+=m*parts
        allocs=6 if reuse else 6+passes-int(fused)
        elements=m*k+k*n+n+m+(2*m*n if reuse else (3-int(fused))*m*n+scratch)
        expected={'uploaded_bytes':4*(m*k+k*n+n),'readback_bytes':4*m,'commands':1,'dispatches':3+passes-int(fused),'buffer_allocations':allocs,'allocated_bytes':4*elements}
        for field,v in expected.items():require(int(r[field])==v,'wrong '+field)
        for field in ('planning_ms','total_ms','prepare_ms','allocation_ms','upload_ms','encode_ms','wait_ms','gpu_ms','readback_ms'):
            v=float(r[field]);require(math.isfinite(v) and v>=0,'invalid '+field)
        groups.setdefault((w,mode),[]).append(float(r['total_ms']));planning.setdefault((w,mode),set()).add(float(r['planning_ms']))
    require(set(groups)=={(w,m) for w in SIZES for m in MODES},'missing group')
    counts={len(v) for v in groups.values()};require(len(counts)==1 and next(iter(counts))>=2,'unbalanced samples');count=next(iter(counts))
    require(seen=={(w,m,i) for w in SIZES for m in MODES for i in range(count)},'missing paired samples')
    require(all(len(v)==1 for v in planning.values()),'planning cost must be one observation per plan')
    for w in SIZES:
        base=next(iter(planning[w,'none']))
        require(all(next(iter(planning[w,m]))>=base for m in MODES),'optimization planning cost below canonical preparation')
    print(lines[0]);print(f'{count} matched samples/mode/workload; prepared-plan whole-call median (inclusive IQR), ms.')
    print('| Workload | None | Fusion | Reuse | Both |');print('| --- | ---: | ---: | ---: | ---: |')
    for w in SIZES:
        cells=[]
        for mode in MODES:
            v=groups[w,mode];q1,_,q3=statistics.quantiles(v,n=4,method='inclusive');cells.append(f'{statistics.median(v):.3f} ({q1:.3f}–{q3:.3f})')
        print('| '+w+' | '+' | '.join(cells)+' |')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);summarize(p.parse_args().csv)
