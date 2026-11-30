#!/usr/bin/env python3
"""Map/sum residency fixtures, using the independent M4/M5 rational/tree oracle."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import argparse
import runpy

HERE = Path(__file__).resolve().parent
REF = runpy.run_path(str(HERE / 'generate_sum.py'))
M4 = REF['M4']
ROOT = HERE.parent

def three_paths(*args, **kwargs):
    text = REF['composed'](*args, **kwargs)
    # Duplicate the self-contained Metal input/expected data for the retained
    # materialized path. Each backend checks independent expected values, not
    # just equality with a second implementation.
    begin = text.index('  - name: metal\n')
    end = text.index('*)\n', begin)
    block = text[begin:end].replace('name: metal\n', 'name: materialized\n', 1)
    block = block.replace('-metal\n', '-materialized-metal\n')
    text = text[:end] + block + text[end:]
    begin = text.index('(* @assert:metal:result')
    end = text.rindex('\nsum(')
    block = text[begin:end].replace('@assert:metal:', '@assert:materialized:')
    return text[:end] + block + text[end:]

def fixtures():
    result = ''
    for f32 in (False, True):
        dtype = 'f32' if f32 else 'i32'
        convert = (lambda v: M4['literal'](str(v))) if f32 else (lambda v: v & REF['MASK'])
        for n in (0, 1, 255, 256, 257, 4097):
            # Multi-pass composition and tail loads; integers also wrap in map.
            values = [convert((i % 9) - 4) if f32 else ((i * 2654435761) & REF['MASK']) for i in range(n)]
            args = [('a', [n], values), ('b', [1], [convert(3)])]
            result += three_paths(f'{dtype}-global-{n}', 'a * b', args,
                                  [('r','mul','a','b')], None, f32)
        for axis, shape in ((0, [257, 3]), (1, [3, 257])):
            args = [('a', shape, [convert(i%13-6) for i in range(shape[0]*shape[1])]),
                    ('b', [shape[1]], [convert(i%5-2) for i in range(shape[1])]),
                    ('c', [shape[0], 1], [convert(i%3) for i in range(shape[0])])]
            result += three_paths(f'{dtype}-axis{axis}-three-inputs', 'a * b + c', args,
                                  [('p','mul','a','b'),('r','add','p','c')], axis, f32)
        result += three_paths(f'{dtype}-empty-unused', 'a + a',
                              [('a',[1,3],[convert(1)]*3),('b',[0,3],[])],
                              [('r','add','a','a')], 0, f32)
        result += three_paths(f'{dtype}-empty-rows', 'a * b',
                              [('a',[2,0],[]),('b',[1],[convert(1)])],
                              [('r','mul','a','b')], 1, f32)
        result += three_paths(f'{dtype}-empty-output', 'a * b',
                              [('a',[0,3],[]),('b',[3],[convert(1)]*3)],
                              [('r','mul','a','b')], 1, f32)
    for name, values, factor in [
        ('cancellation', [0x4b800000,0x3f800000,0x3f800000,0xcb800000], 0x3f800000),
        ('signed-ftz-map', [1,0x80000001,0x00800000,0x80800000], 0x3f7fffff),
        ('exceptional', [0x7f800000,0xff800000,0x7fc12345,0x3f800000], 0x3f800000),
        ('overflow-tail', [0x7f7fffff]*257, 0x40000000),
        ('nan-tail', [0]*256+[0x7f800001], 0x3f800000),
    ]:
        result += three_paths(name, 'a * b',
                              [('a',[len(values)],values),('b',[1],[factor])],
                              [('r','mul','a','b')], None, True)
    # Exactly rounded multiplication then addition must remain two operations.
    result += three_paths('no-fma', 'a * b + c',
        [('a',[1],[0x3f800001]), ('b',[1],[0x3f7ffffe]),
         ('c',[1],[0xbf800000])],
        [('p','mul','a','b'),('r','add','p','c')], None, True)
    return result.rstrip() + '\n'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    REF['anchors']()
    text = fixtures()
    path = ROOT / 'acceptance_m6' / 'composition.ml'
    if args.check:
        REF['require'](set(path.parent.glob('*.ml')) == {path}, 'M6 fixture file set differs')
        REF['require'](path.read_text() == text, 'M6 fixtures differ')
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    print('M6 independent map/tree oracle and three-path fixtures verified')

if __name__ == '__main__':
    main()
