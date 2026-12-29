#!/usr/bin/env python3
"""Independent stable CLI JSON, planning, diagnostics and backend acceptance."""
import argparse,json,subprocess,tempfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cli',required=True);p.add_argument('--require-metal',action='store_true');a=p.parse_args()
cli=str(Path(a.cli).resolve())
def command(argv,code=0,message=''):
    result=subprocess.run([cli,*argv],capture_output=True,text=True)
    if result.returncode!=code or message not in result.stderr:raise RuntimeError(str(argv)+'\n'+result.stdout+result.stderr)
    if code and result.stdout:raise RuntimeError('failure emitted non-JSON stdout: '+result.stdout)
    return result
assert command(['--version']).stdout.split()==['SconeML','1.0.0-rc.1']
assert 'usage:' in command(['--help']).stdout
available=json.loads(command(['--capabilities']).stdout)['metalAvailable']
if a.require_metal and not available:raise RuntimeError('real Metal required for CLI acceptance')
report=command(['--self-test']).stdout.splitlines()
assert report[0].startswith(command(['--version']).stdout.strip()+', ') and report[0].endswith(', no GPU that SconeML can use')!=available
assert all(line[26:].startswith('ok') for line in report[2:-2]) and len(report[2:-2])==(10 if available else 8)
assert report[-1].startswith('All ') and ('CPU and the GPU' in report[-1])==available and ('Nothing ran on a GPU' in report[-1])!=available
command(['--self-test','--explain'],2,'unknown option')
with tempfile.TemporaryDirectory(prefix='sconeml-cli-') as tmp:
    folder=Path(tmp);source=folder/'program.scone';data=folder/'input.json';dump=folder/'plan.json'
    def files(program,obj):source.write_text(program);data.write_text(json.dumps(obj));return ['--program',str(source),'--inputs',str(data)]
    f32={'dtype':'f32','arguments':[{'name':'x','shape':[2,3],'values':['0x3f800000','0x40000000','0x40400000','0x40800000','0x40a00000','0x40c00000']},{'name':'w','shape':[3,4],'values':['0x3f800000','0x40000000','0x40400000','0x40800000','0x40a00000','0x40c00000','0x40e00000','0x41000000','0x41100000','0x41200000','0x41300000','0x41400000']},{'name':'b','shape':[4],'values':['0x3f800000','0x40000000','0x40400000','0x40800000']}]}
    base=files('let y=matmul(x,w)+b in sum(y,axis=1)',f32)
    result=json.loads(command(base).stdout);assert result['values']==['0x43460000','0x43d80000'] and result['shape']==[2] and result['statistics'] is None
    plan=json.loads(command(base+['--backend','optimized','--explain','--dump-plan',str(dump)]).stdout)['plan']
    assert plan['needsMetal'] and plan['requestedBytes']==128 and len(plan['steps'])==2 and json.loads(dump.read_text())==plan
    if available:
        for backend in ('metal','resident','optimized'):
            for kernel in ('auto','baseline','tiled','blocked'):
                result=json.loads(command(base+['--backend',backend,'--kernel',kernel]).stdout)
                assert result['values']==['0x43460000','0x43d80000'] and result['shape']==[2]
                stats=result['statistics'];assert stats['dispatches']==(2 if backend=='optimized' else 3) and stats['commandBuffers']==(3 if backend=='metal' else 1)
                assert stats['uploadedBytes']==(152 if backend=='metal' else 88) and stats['readbackBytes']==(72 if backend=='metal' else 8)
                assert (stats['allocatedBytes'] is None)==(backend=='metal')
        for backend,steps in (('resident',[('matmul',[3]),('add',[4]),('sum',[5])]),('optimized',[('matmul',[3]),('sum',[4,5])])):
            result=json.loads(command(base+['--backend',backend,'--profile']).stdout);profile=result['profile']
            assert result['values']==['0x43460000','0x43d80000'] and profile['runGpuMs']>0
            assert [(s['operation'],s['values']) for s in profile['steps']]==steps and all(s['gpuMs']>0 and s['dtype']=='f32' for s in profile['steps'])
            assert [s['shape'] for s in profile['steps']]==([[2,4],[2,4],[2]] if backend=='resident' else [[2,4],[2]])
        assert 'profile' not in json.loads(command(base+['--backend','optimized']).stdout)
    else:
        for backend in ('metal','resident','optimized'):command(base+['--backend',backend],1,'execution')
    command(base+['--backend','nonsense'],2,'unknown backend')
    command(base+['--kernel','tiled'],2,'f32 Metal backend')
    command(base+['--optimizations','none'],2,'requires --backend optimized')
    command(base+['--profile'],2,'requires --backend resident or optimized')
    command(base+['--backend','metal','--profile'],2,'requires --backend resident or optimized')
    command(base+['--backend','optimized','--profile','--explain'],2,'--explain does not')
    command(base+['--backend','cpu','--backend','cpu'],2,'duplicate option')
    command(base+['--unknown'],2,'unknown option')
    command(base+['--dump-plan'],2,'missing value')
    command(base+['--dump-plan',str(folder/'missing'/'plan.json')],2,'cannot write plan')
    source.write_text('let y=unknown in y');command(base,2,'frontend')
    source.write_text('sum(x,axis=-1)');command(base,2,'outside input rank')
    source.write_text('x');data.write_text('{broken');command(base,2,'input')
    bad=json.loads(json.dumps(f32));bad['unknown']=True;files('x',bad);command(base,2,'unknown JSON field')
    bad=json.loads(json.dumps(f32));bad['arguments'][0]['values'][0]=1;files('x',bad);command(base,2,'hex strings')
    bad=json.loads(json.dumps(f32));bad['arguments'][0]['values'][0]='0xNOTHEX00';files('x',bad);command(base,2,'bit string')
    bad=json.loads(json.dumps(f32));bad['arguments'][0]['shape']=[0,4294967296];files('x',bad);command(base,2,'nonnegative u32')
    bad=json.loads(json.dumps(f32));bad['arguments'][0]['values']=[];files('x',bad);command(base,2,'storage count')
    ints={'dtype':'i32','arguments':[{'name':'a','shape':[2],'values':[2147483647,1]}]}
    base=files('sum(a+1)',ints);result=json.loads(command(base).stdout);assert result['values']==[-2147483646] and result['shape']==[]
    if available:
        for backend in ('metal','resident','optimized'):assert json.loads(command(base+['--backend',backend]).stdout)['values']==[-2147483646]
    ints['arguments'][0]['values'][0]=2147483648;files('a',ints);command(base,2,'signed 32-bit')
    mixed={'dtype':'f32','arguments':[{'name':'i','dtype':'i32','shape':[2],'values':[1,-3]},{'name':'h','dtype':'f16','shape':[2],'values':['0x3e00','0x0001']},{'name':'x','shape':[2],'values':['0x40000000','0x3f800000']}]}
    base=files('gather(h,i,axis=0), i*3l, cast(h,f32)*x',mixed)
    for backend in ('cpu','metal','resident','optimized') if available else ('cpu',):
        result=json.loads(command(base+['--backend',backend]).stdout);assert result['dtype']=='f32'
        assert result['results']==[{'dtype':'f16','shape':[2],'values':['0x0001','0x3e00']},{'dtype':'i32','shape':[2],'values':[3,-9]},{'shape':[2],'values':['0x40400000','0x33800000']}],result
    mixed['arguments'][1]['values'][0]='0x3e000000';files('h',mixed);command(base,2,'four hex digits')
    files('i+x',{**mixed,'arguments':[mixed['arguments'][0],mixed['arguments'][2]]});command(base,2,'dtype mismatch')
    leaf={'dtype':'f32','arguments':[{'name':'a','shape':[3],'values':['0x00000001','0x80000000','0x7f800001']}]}
    base=files('a',leaf)
    for backend in ('cpu','metal','resident','optimized'):assert json.loads(command(base+['--backend',backend]).stdout)['values']==leaf['arguments'][0]['values']
    empty={'dtype':'f32','arguments':[{'name':'a','shape':[2,0],'values':[]},{'name':'b','shape':[0,3],'values':[]}]}
    base=files('matmul(a,b)',empty)
    for backend in ('cpu','metal','resident','optimized'):
        result=json.loads(command(base+['--backend',backend]).stdout);assert result['values']==['0x00000000']*6 and result['shape']==[2,3]
    base=files('-0',{'dtype':'f32','arguments':[]});assert json.loads(command(base).stdout)['values']==['0x80000000']
    base=files('let y=a+1 in y, a, max(y)',{'dtype':'i32','arguments':[{'name':'a','shape':[2],'values':[3,-4]}]})
    several=[{'shape':[2],'values':[4,-3]},{'shape':[2],'values':[3,-4]},{'shape':[],'values':[4]}]
    for backend in ('cpu','metal','resident','optimized') if available else ('cpu',):
        result=json.loads(command(base+['--backend',backend]).stdout);assert result['results']==several and 'values' not in result
    assert json.loads(command(base+['--explain']).stdout)['plan']['resultShapes']==[[2],[2],[]]
    bad=json.loads(json.dumps(f32));bad['dtype']='f64';files('x',bad);command(base,2,'dtype must be')
    bad=json.loads(json.dumps(f32));bad['arguments'][0]['shape']=[1]*8+[6];files('x',bad);command(base,2,'rank must be')
    bad=json.loads(json.dumps(f32));bad['arguments'][0]['name']='b';files('x',bad);command(base,2,'duplicate')
    source.write_text(' '*(1024*1024+1));command(base,2,'file exceeds supported size')
    source.write_text('a')
    with data.open('wb') as stream:stream.truncate(64*1024*1024+1)
    command(base,2,'file exceeds supported size')
    base=files('let y=matmul(x,w)+b in sum(y+b,axis=1)',f32)
    for policy,steps,allocs in (('none',4,7),('fuse',2,5),('reuse',4,6),('both',2,5)):
        result=json.loads(command(base+['--backend','optimized','--optimizations',policy,'--explain']).stdout)['plan'];assert len(result['steps'])==steps and len(result['allocations'])==allocs
print('CLI JSON/results/plans/diagnostics/backend/identity acceptance passed; Metal='+str(available))
