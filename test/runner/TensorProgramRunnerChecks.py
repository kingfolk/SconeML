#!/usr/bin/env python3
"""Exercise composed schema, independent bits and strict device behavior."""
import argparse
import subprocess
import tempfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--runner',required=True);p.add_argument('--fixtures',required=True,type=Path)
a=p.parse_args()
source=(a.fixtures/'numerics.ml').read_text()
def case(name):
    return next('(* @case '+s for s in source.split('(* @case ')[1:] if s.startswith(name+' *)'))
with tempfile.TemporaryDirectory(prefix='sconeml-program-') as tmp:
    def check(name,text,ok,options=(),message=''):
        path=Path(tmp)/(name+'.ml');path.write_text(text)
        result=subprocess.run([a.runner,'--file',str(path),*options],capture_output=True,text=True)
        output=result.stdout+result.stderr
        if (result.returncode==0)!=ok or message not in output:
            raise RuntimeError(name+': '+output)
    basic=case('map-no-contraction')
    check('positive',basic,True,('--run','cpu'))
    check('wrong-bits',basic.replace('(* @assert:cpu:result\n[0x00000000]','(* @assert:cpu:result\n[0x80000000]'),False,('--run','cpu'),message='expected')
    check('wrong-profile',basic.replace('f32-composed-materialized-v1','f32-ftz'),False,message='profile')
    check('wrong-dtype',basic.replace('dtype: f32','dtype: i32'),False,message='dtype')
    check('strict-unavailable',basic,False,('--run','tiled-metal','--no-metal','--require-metal'),message='required device unavailable')
    check('ordinary-unavailable',basic,True,('--run','tiled-metal','--no-metal'),message='SKIP')
    check('strict-empty-chain',case('composed-2-3-0-axis-None'),True,('--run','tiled-metal','--no-metal','--require-metal'),message='1 passed, 0 skipped')
    check('strict-direct-return',case('direct-input-bits'),True,('--run','metal','--no-metal','--require-metal'),message='1 passed, 0 skipped')
    shape=basic.replace('(* @assert:cpu:shape\n[1]','(* @assert:cpu:shape\n[]')
    check('wrong-result-shape',shape,False,('--run','cpu'),message='shape')
print('Tensor program schema, expected bits/shape and strict device mutations passed')
