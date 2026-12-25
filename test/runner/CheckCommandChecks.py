#!/usr/bin/env python3
"""Checks `sconeml check`: verdicts, codes, places, launches and exit status."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cli', required=True)
parser.add_argument('--examples', type=Path,
                    default=Path(__file__).resolve().parent / '../../examples/kernels')
options = parser.parse_args()
cli = str(Path(options.cli).resolve())
folder = tempfile.TemporaryDirectory(prefix='sconeml-check-')
PROPERTIES = ('races', 'bounds', 'reads', 'loops')
CODES = {'races': 'race', 'bounds': 'outer-index', 'reads': 'undefined-read',
         'loops': 'endless-loop'}


def run(arguments, status, stdin='', **environment):
    result = subprocess.run([cli, 'check', *arguments], input=stdin, text=True,
                            capture_output=True, env={**os.environ, **environment})
    assert result.returncode == status, (arguments, result)
    # An answer is JSON on stdout alone, and anything else a message on stderr.
    if status in (0, 3):
        assert not result.stderr, result
        return result.stdout
    assert not result.stdout and result.stderr.startswith('sconeml: check: '), result
    return result.stderr


def check(kernel, status, *arguments):
    """The answer about a kernel that is given as text."""
    return json.loads(run(['-', *arguments], status, kernel))


def replay(kernel, launch, status):
    path = Path(folder.name) / 'launch.json'
    path.write_text(json.dumps(launch))
    return check(kernel, status, '--launch', str(path))


def kernel(body, group='4 1 1'):
    return (f'(kernel k (group {group})\n(input x u32) (output y u32) (parameter n u32) '
            f'(shared s u32 8)\n{body})')


def lines(diagnostic):
    return [place['line'] for place in diagnostic['places']]


assert 'usage: sconeml check' in run(['--help'], 0)

# An accepted kernel, as file and as standard input.
scale = options.examples / 'scale.kernel'
answer = json.loads(run([str(scale)], 0))
assert answer == check(scale.read_text(), 0) and answer == {
    'version': answer['version'], 'kernel': 'scale', 'accepted': True,
    'properties': {p: 'proven' for p in PROPERTIES}, 'diagnostics': []}, answer

# Each error has a code, places and a launch, on which it happens again.
ERRORS = [
    ('races', '(store s (local_index) n)\n(let r (load s (u32 0)))', [4, 3],
     'data race on s[0] with the write at 3:1'),
    ('races', '(store s\n(u32 1) n)', [3, 3], 'data race on s[1] with the write at 3:1'),
    ('races', '(let r (load s (local_index)))\n(store s (u32 2) n)', [4, 3],
     'data race on s[2] with the read at 3:1'),
    ('races', '(let a (atomic_add y (u32 0) n))\n(store y (u32 0) n)', [4, 3],
     'data race on y[0] with the atomic operation at 3:1'),
    ('bounds', '\n(store s (add (local_index) (u32 5)) n)', [4], 'index 8 is outside s of 8'),
    ('reads', '(if (lt (local_index) (u32 3)) (then (store s (local_index) n)))\n(barrier)\n'
     '(let r (load s (local_index)))', [5], 'read of undefined s[3]'),
    ('loops', '(var i n)\n(while (test (lt i (u32 9))) (set i (or i (u32 0))))', [4],
     'the loop never ends'),
]
for wrong, body, places, message in ERRORS:
    text = kernel(body)
    answer = check(text, 3)
    assert not answer['accepted'] and answer['kernel'] == 'k', answer
    assert answer['properties'][wrong] == 'refuted', answer
    error, = [d for d in answer['diagnostics'] if d['code'] == CODES[wrong]]
    assert error['verdict'] == 'refuted' and message in error['message'], error
    assert lines(error) == places and len(error['thread']) == len(error['group']) == 3, error
    launch = error.pop('launch')
    assert set(launch) == {'groups', 'parameters', 'buffers'}, launch
    again = replay(text, launch, 3)
    del error['verdict']
    assert not again['passed'] and 'accepted' not in again and error in again['diagnostics'], \
        (error, again)

# The other access of a race is the latest one by another thread: of the same
# group, or if a barrier orders those, of another group.
some = {'groups': [2, 1, 1], 'parameters': {'n': 0},
        'buffers': {'x': {'length': 1}, 'y': {'length': 1}}}
first = '(if (eq (local_index) (u32 0)) (then\n'
for body, places in [
        (f'(let a (load s n))\n{first}(let b (load s n))\n(store s n n)))', [6, 3]),
        ('(if (eq (group_id 0) (u32 0)) (then\n(let a (load y n))))\n'
         '(if (eq (group_id 0) (u32 1)) (then\n(let b (load y n))\n(storage_barrier)\n'
         f'{first}(let c (load y n))\n(store y n n)))))', [10, 4])]:
    answer = replay(kernel('(store s (local_index) n)\n(barrier)\n'.replace('\n', ' ') + body),
                    some, 3)
    race, = answer['diagnostics']
    assert race['code'] == 'race' and lines(race) == places, (places, answer)

# An open question has places, but no launch. The offset stays below 8, which
# the verifier does not find.
answer = check(kernel('(var o (u32 0))\n(for i (u32 0) (u32 1)\n(store s o n)\n'
                      '(set o (add o (u32 3))))', '1 1 1'), 3)
assert answer['properties'] == {p: 'unproven' if p == 'bounds' else 'proven'
                                for p in PROPERTIES} and not answer['accepted'], answer
assert answer['diagnostics'] == [{
    'code': 'outer-index', 'verdict': 'unproven', 'places': [{'line': 5, 'column': 1}],
    'message': 'cannot exclude an outer index: write of s at 5:1'}], answer
answer = check(kernel('(let i (add (u32 2) (load y (u32 0))))\n(if (lt (u32 0) (length y)) (then\n'
                      '(var j i)\n(while (test (lt j (u32 9))) (set j (load y (u32 0))))))',
                      '1 1 1'), 3)
question, = [d for d in answer['diagnostics'] if d['code'] == 'endless-loop']
assert answer['properties']['loops'] == 'unproven' and question == {
    'code': 'endless-loop', 'verdict': 'unproven', 'places': [{'line': 6, 'column': 1}],
    'message': 'cannot exclude an endless loop at 6:1'}, answer

# The contents of buffers can matter, and labels name the source.
text = kernel(';@ demo.ml:7:3\n(if (lt n (length x)) (then\n;@ demo.ml:8:5\n'
              '(store s (load x n) n)))', '1 1 1')
answer = check(text, 3)
error, = answer['diagnostics']
assert error['code'] == 'outer-index' and error['places'] == [
    {'line': 6, 'column': 1, 'source': 'demo.ml:8:5'}], error
assert any(int(v) >= 8 for v in error['launch']['buffers']['x']['values'].values()), error
assert replay(text, error['launch'], 3)['diagnostics'][0]['message'] == error['message']

# Texts that are not kernels.
for code, text, line, column in [
        ('syntax', '(kernel k (group 1 1 1)', 1, 1),
        ('syntax', '(kernel k (group 1 1 1)\n (stor y (u32 0) n))', 2, 2),
        ('name', kernel('(set m n)'), 3, 6),
        ('type', kernel('(store s (u32 0) (add n (i32 1)))'), 3, 25),
        ('limit', '(kernel k (group 2048 1 1))', 1, 11),
        ('barrier', kernel('(if (lt (local_index) n) (then\n(barrier)))'), 4, 1),
        ('requirement', '(kernel k (group 1 1 1) (requires (eq (local_index) (u32 0))))', 1, 35),
        ('requirement', '(kernel k (group 1 1 1) (parameter n u32)\n'
         '(requires (lt n (u32 0))))', 2, 1)]:
    answer = check(text, 3)
    error, = answer['diagnostics']
    assert error['code'] == code and not answer['accepted'], (code, answer)
    assert error['places'] == [{'line': line, 'column': column}] and error['message'], (code, error)
    assert 'properties' not in answer, answer
answer = replay('(kernel', {}, 3)
assert answer['passed'] is False and answer['diagnostics'][0]['code'] == 'syntax', answer

# A launch that passes prints what the kernel wrote. All types keep their bits.
types = '''(kernel types (group 2 1 1)
(input a f32) (input b f16x2) (output c f16x2) (output d i32) (output e f32)
(parameter f f16) (parameter g i32)
(let i (local_index))
(store c i (add (load b i) (vector f16x2 f)))
(store d i (add g (convert i32 i)))
(store e i (neg (load a i))))'''
launch = {'groups': [1, 1, 1], 'parameters': {'f': '0x3c00', 'g': -2},
          'buffers': {'a': {'values': ['0x3f800000', '0x7fc00000']},
                      'b': {'length': 2, 'values': {'1': ['0x3c00', '0x4000']}},
                      'c': {'length': 2}, 'd': {'length': 3, 'values': [7, 8, -9]},
                      'e': {'length': 2}}}
assert replay(types, launch, 0) == {
    'version': answer['version'], 'kernel': 'types', 'passed': True, 'diagnostics': [],
    'buffers': {'c': {'length': 2, 'values': [['0x3c00', '0x3c00'], ['0x4000', '0x4200']]},
                'd': {'length': 3, 'values': [-2, -1, -9]},
                'e': {'length': 2, 'values': ['0xbf800000', '0xffc00000']}}}

# Launches that do not fit the kernel are wrong arguments, not wrong kernels.
def altered(change):
    result = json.loads(json.dumps(launch))
    change(result)
    return result


for message, change in [
        ('has no parameter g', lambda x: x['parameters'].pop('g')),
        ('parameters that the kernel', lambda x: x['parameters'].update(h=1)),
        ('has no buffer c', lambda x: x['buffers'].pop('c')),
        ('buffers that the kernel', lambda x: x['buffers'].update(z={'length': 1})),
        ('needs a length', lambda x: x['buffers']['c'].pop('length')),
        ('another length', lambda x: x['buffers']['d'].update(length=2)),
        ('no element 2', lambda x: x['buffers']['b'].update(values={'2': ['0x0000'] * 2})),
        ('no element -1', lambda x: x['buffers']['b'].update(values={'-1': ['0x0000'] * 2})),
        ('list of 2 values', lambda x: x['buffers']['b'].update(values={'1': '0x3c00'})),
        ('four hex digits', lambda x: x['parameters'].update(f='0x3f800000')),
        ('hex strings', lambda x: x['parameters'].update(f=1.0)),
        ('signed 32-bit', lambda x: x['parameters'].update(g=1 << 31)),
        ('at most 256 MiB', lambda x: x['buffers']['c'].update(length=(1 << 32) - 1)),
        ('three numbers', lambda x: x.update(groups=[1, 1])),
        ('unsigned 32-bit', lambda x: x.update(groups=[1, 1, -1])),
        ('unknown JSON field', lambda x: x.update(seed=1))]:
    path = Path(folder.name) / 'wrong.json'
    path.write_text(json.dumps(altered(change)))
    problem = run(['-', '--launch', str(path)], 2, types)
    assert message in problem, (message, problem)
short = {'groups': [1, 1, 1], 'parameters': {},
         'buffers': {'x': {'length': 64}, 'y': {'length': 63}}}
path.write_text(json.dumps(short))
race = str(options.examples / 'reverse-race.kernel')
assert 'does not meet the requirement' in run([race, '--launch', str(path)], 2)

# Wrong arguments, and no solver.
for message, arguments in [
        ('a kernel is required', []), ('one kernel at a time', [race, race]),
        ('unknown option', [race, '--fast']), ('duplicate option', [race] + ['--timeout', '9'] * 2),
        ('missing value', [race, '--launch']), ('milliseconds', [race, '--timeout', '0']),
        ('milliseconds', [race, '--timeout', '9s']), ('cannot read', [race + '.missing']),
        ('standard input', ['-', '--launch', '-']),
        ('is for proofs', [race, '--launch', str(path), '--timeout', '9'])]:
    assert message in run(arguments, 2), message
assert 'install z3' in run([race], 1, SCONEML_Z3='/missing/z3')

# The loop that a program follows: read the answer, mend the kernel, ask again.
answer = json.loads(run([race], 3))
error, = [d for d in answer['diagnostics'] if d['code'] == 'race']
source = Path(race).read_text().splitlines()
source.insert(error['places'][0]['line'] - 1, '  (barrier)')
assert check('\n'.join(source), 0)['accepted']
print('Check command: verdicts, codes, places, launches and exit status passed')
