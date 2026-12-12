#!/usr/bin/env python3
"""Mutation checks for matmul schema, exact expected bits and device skip rules."""
import argparse
import subprocess
import tempfile
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runner',required=True)
args=parser.parse_args()
base='''(* @test
version: 1
input: source
runs:
  - name: run
    pipeline: matmul-f32-cpu
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [1,1]
        values: [0x80000000]
      - name: b
        dtype: f32
        shape: [1,1]
        values: [1]
*)
(* @assert:run:result
[0x00000000]
*)
(* @assert:run:shape
[1,1]
*)
matmul(a,b)
'''
with tempfile.TemporaryDirectory(prefix='sconeml-matmul-') as scratch:
    def run(name,text,success,options=(),message=''):
        path=Path(scratch)/(name+'.ml');path.write_text(text)
        result=subprocess.run([args.runner,'--file',str(path),*options],capture_output=True,text=True)
        output=result.stdout+result.stderr
        if (result.returncode==0)!=success or message not in output:
            raise RuntimeError(name+': unexpected runner outcome\n'+output)
    run('positive',base,True)
    run('negative-zero',base.replace('[0x00000000]','[0x80000000]'),False,message='expected')
    run('wrong-shape',base.replace('(* @assert:run:shape\n[1,1]','(* @assert:run:shape\n[1,2]'),False,message='shape')
    run('wrong-profile',base.replace('f32-matmul-korder-ftz','f32-ftz'),False,message='profile')
    run('missing-profile',base.replace('    profile: f32-matmul-korder-ftz\n',''),False,message='profile')
    run('wrong-dtype',base.replace('dtype: f32','dtype: i32'),False,message='dtype')
    run('missing-shape',base.replace('(* @assert:run:shape\n[1,1]\n*)\n',''),False,message='requires shape')
    gpu=base.replace('matmul-f32-cpu','matmul-f32-metal')
    run('strict-unavailable',gpu,False,('--no-metal','--require-metal'),message='required device unavailable')
    run('ordinary-unavailable',gpu,True,('--no-metal',),message='SKIP')
    width=gpu.replace('    profile:', '    threads-per-group: 4294967296\n    profile:')
    width=width.replace('(* @assert:run:result\n[0x00000000]\n*)\n(* @assert:run:shape\n[1,1]\n*)',
        '(* @assert:run:error\nstage: gpu-lowering\nmessage: "threads per threadgroup"\n*)')
    run('invalid-width-before-skip',width,True,('--no-metal','--require-metal'))
    empty=gpu.replace('shape: [1,1]\n        values: [0x80000000]','shape: [1,0]\n        values: []').replace('shape: [1,1]\n        values: [1]','shape: [0,1]\n        values: []')
    run('strict-empty-identity',empty,True,('--no-metal','--require-metal'),message='1 passed, 0 skipped')
    tiled=gpu.replace('matmul-f32-metal','matmul-f32-tiled-metal')
    run('tiled-strict-unavailable',tiled,False,('--no-metal','--require-metal'),message='required device unavailable')
    run('tiled-ordinary-unavailable',tiled,True,('--no-metal',),message='SKIP')
    run('tiled-invalid-width-before-skip',width.replace('matmul-f32-metal','matmul-f32-tiled-metal').replace('4294967296','64').replace('threads per threadgroup','256 threads'),True,('--no-metal','--require-metal'))
    run('tiled-strict-empty',empty.replace('matmul-f32-metal','matmul-f32-tiled-metal'),True,('--no-metal','--require-metal'),message='1 passed, 0 skipped')
    run('tiled-wrong-profile',tiled.replace('f32-matmul-korder-ftz','f32-ftz'),False,message='profile')
print('Matmul baseline/tiled schema, exact-zero, shape and strict/empty device-skip mutations passed')
