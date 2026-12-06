#!/usr/bin/env python3
"""Independent exact binary32 expectations across matmul tile boundaries."""
import sys
sys.dont_write_bytecode = True
import argparse
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M7 = runpy.run_path(str(HERE / 'generate_matmul.py'))
REF = M7['REF']
require = REF['require']
emit = M7['emit']
numbers = M7['numbers']
MODES = ('cpu', 'metal', 'tiled-metal')


def cross(k, index, a, b):
    left, right = [0] * k, [0x3f800000] * k
    left[index:index+len(a)] = a
    right[index:index+len(b)] = b
    return left, right


def anchors():
    M7['anchors']()
    for k, index in ((18, 14), (34, 30)):
        a, b = cross(k, index, [0x4b800000, 0x3f800000, 0x3f800000, 0xcb800000], [0x3f800000]*4)
        require(M7['dot'](a, b) == 0, 'cross-block ascending-k anchor')
    a, b = cross(17, 15, [0xbf800000, 0x3f800001], [0x3f800000, 0x3f7ffffe])
    require(M7['dot'](a, b) == 0, 'cross-block non-FMA anchor')
    a, b = cross(17, 16, [0x00800000], [0x3f7fffff])
    require(M7['dot'](a, b) == 0, 'cross-block pre-round product tininess')
    a, b = cross(17, 15, [0x00800001, 0x80800000], [0x3f800000]*2)
    require(M7['dot'](a, b) == 0, 'cross-block accumulator FTZ')


def numerics():
    text = ''
    state = 0x5c0e0010
    for m, k, n in ((15,17,16), (16,15,17), (17,16,15),
                     (31,33,2), (2,31,33), (33,2,31),
                     (1,15,257), (1,16,257), (1,17,257), (3,33,17)):
        values = []
        for _ in range(m*k+k*n):
            state = (1664525*state+1013904223) & 0xffffffff
            values.append((state & 0x807fffff) | ((104+(state >> 24) % 35) << 23))
        text += emit(f'finite-tile-{m}-{k}-{n}', [m,k], values[:m*k],
                     [k,n], values[m*k:], MODES, bound=True)
    cases = []
    for k, index in ((18,14), (34,30)):
        a, b = cross(k, index, [0x4b800000,0x3f800000,0x3f800000,0xcb800000], [0x3f800000]*4)
        cases.append((f'cross-{index+2}-ascending-order', a, b))
    for name, k, index, a, b in (
        ('cross-16-no-fma',17,15,[0xbf800000,0x3f800001],[0x3f800000,0x3f7ffffe]),
        ('cross-16-pre-round-tiny',17,16,[0x00800000],[0x3f7fffff]),
        ('cross-16-accumulator-ftz',17,15,[0x00800001,0x80800000],[0x3f800000]*2),
        ('cross-16-infinity-cancellation',17,15,[0x7f800000,0xff800000],[0x3f800000]*2),
        ('cross-16-invalid-product',17,16,[0x7f800000],[0]),
        ('cross-32-overflow',33,31,[0x7f7fffff,0xff7fffff],[0x40000000]*2),
        ('cross-32-signaling-nan',33,32,[0x7f800001],[0x3f800000]),
    ):
        a, b = cross(k,index,a,b)
        cases.append((name,a,b))
    for name,a,b in cases:
        text += emit(name,[1,len(a)],a,[len(b),1],b,MODES)
    a = numbers([1]*(17*17))
    a[-1] = 0x7f800001
    text += emit('nan-last-row-last-inner',[17,17],a,[17,17],numbers([1]*(17*17)),MODES)
    for m,k,n in ((0,17,33),(17,0,33),(17,33,0)):
        text += emit(f'identity-{m}-{k}-{n}',[m,k],numbers([1]*(m*k)),[k,n],numbers([1]*(k*n)),MODES)
    return text


def shader():
    text = emit('full-tiled-shader',[17,19],[0]*(17*19),[19,23],[0]*(19*23),('tiled-msl',))
    begin = text.index('(* @assert:tiled-msl:result')
    end = text.index('matmul(a,b)',begin)
    golden = (HERE/'msl/matmul-tiled16.msl').read_text()
    return text[:begin] + '(* @assert:tiled-msl:text-equal\n'+golden+'*)\n(* @assert:tiled-msl:entrypoint\nmatmul_tiled16\n*)\n' + text[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    anchors()
    outputs = {'numerics.ml': numerics(),
               'invalid.ml': M7['acceptance_invalid']().replace('matmul-f32-metal','matmul-f32-tiled-metal'),
               'shader.ml': shader()}
    folder = ROOT/'acceptance_m10'
    if args.check:
        require({p.name for p in folder.glob('*.ml')} == set(outputs), 'M10 fixture file set differs')
    else:
        folder.mkdir(exist_ok=True)
    for name,text in outputs.items():
        path = folder/name
        text = text.rstrip()+'\n'
        if args.check:
            require(path.read_text() == text, 'M10 fixture differs: '+name)
        else:
            path.write_text(text)
    print('M10 independent cross-tile rational anchors and three fixture files verified')


if __name__ == '__main__':
    main()
