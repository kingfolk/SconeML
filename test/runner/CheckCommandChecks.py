#!/usr/bin/env python3
"""Checks `sconeml check`: verdicts, codes, places, launches, results and exit status."""
import argparse
import hashlib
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
PROPERTIES = ('races', 'bounds', 'reads', 'loops', 'lanes')
CODES = {'races': 'race', 'bounds': 'outer-index', 'reads': 'undefined-read',
         'loops': 'endless-loop', 'lanes': 'inactive-lane'}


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
    'digests': {'kernel': hashlib.sha256(scale.read_bytes()).hexdigest()},
    'properties': {p: 'proven' for p in PROPERTIES}, 'diagnostics': []}, answer

# Force an inconclusive fast pass. The real solver must receive each
# original formula unchanged, using only the remaining per-query budget.
probe = Path(folder.name) / 'probe'
probe.write_text("""#!/usr/bin/env python3
import os, subprocess, sys
from pathlib import Path
text = sys.stdin.read()
Path(__file__).with_suffix(f'.{os.getpid()}.smt2').write_text(text)
if '(set-option :smt.arith.solver 2)' in text:
    for _ in range(text.count('(check-sat)')):
        print('unknown')
else:
    sys.exit(subprocess.run([os.environ['REAL_Z3'], *sys.argv[1:]], input=text, text=True).returncode)
""")
probe.chmod(0o700)
env = dict(SCONEML_Z3=str(probe), REAL_Z3=os.environ.get('SCONEML_Z3') or 'z3')
assert json.loads(run([str(scale), '--timeout', '4001'], 0, **env)) == answer
fast, retried = [], []
for script in Path(folder.name).glob('probe.*.smt2'):
    budget, text = script.read_text().split('\n', 1)
    if budget == '(set-option :timeout 2001)':
        fast.extend(q.removeprefix('(set-option :smt.arith.solver 2)\n')
                    for q in text.split('(reset)\n') if q)
    elif budget == '(set-option :timeout 2000)':
        retried.append(text)
assert fast and sorted(fast) == sorted(retried)
unsafe = kernel('(store s (add (local_index) (u32 5)) n)')
assert json.loads(run(['-'], 3, unsafe, **env))['properties']['bounds'] == 'refuted'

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
        ('missing value', [race, '--launch']), ('need a --spec', [race, '--mutations', '5']),
        ('need a --spec', [race, '--spec-digest', '0' * 64]),
        ('64 lowercase hex', [race, '--spec', race, '--spec-digest', 'AB']),
        ('number of changes', [race, '--spec', race, '--mutations', '-1']), ('milliseconds', [race, '--timeout', '0']),
        ('milliseconds', [race, '--timeout', '9s']), ('cannot read', [race + '.missing']),
        ('standard input', ['-', '--launch', '-']),
        ('proves nothing', [race, '--launch', str(path), '--timeout', '9']),
        ('proves nothing', [race, '--launch', str(path), '--spec', str(path)]),
        ('standard input', ['-', '--spec', '-'])]:
    assert message in run(arguments, 2), message
assert 'install z3' in run([race], 1, SCONEML_Z3='/missing/z3')

# Specifications: a kernel computes the results of a tensor program.
def specified(kernel, specification, status):
    path = Path(folder.name) / 'spec.json'
    path.write_text(json.dumps(specification))
    return check(kernel, status, '--spec', str(path))


KERNEL = """(kernel identity (group 32 1 1) (subgroup 32)
  (input x i32) (output y i32)
  (requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))
  (let i (global_id 0))
  (let inside (and (lt i (length x)) (lt i (length y))))
  (if GUARD
    (then
      (let a (subgroup_broadcast (i32 42) (u32 0)))
      (if inside (then (store y i (add (load x i) (sub a a))))))
    (else
      (if inside (then (store y i (load x i)))))))
"""
SPEC = {
    "program": "x", "dtype": "i32", "parameters": {},
    "inputs": {"x": {"shape": ["n"]}},
    "outputs": [{"name": "y", "shape": ["n"]}],
    "threads": ["n", 1, 1], "sizes": [{"n": 32}],
    "supports": {"n": [1, 64]}, "general": True,
}
LAUNCH = {
    "groups": [1, 1, 1], "parameters": {},
    "buffers": {"x": {"values": list(range(32))}, "y": {"length": 32}},
}


for guard, status in [('(bool true)', 0), ('(eq (lane) (u32 1))', 3)]:
    identity = KERNEL.replace("GUARD", guard)
    proof = specified(identity, SPEC, status)
    execution = replay(identity, LAUNCH, status)
    assert proof["accepted"] == execution["passed"] == (status == 0), proof
    if status:
        assert proof["properties"]["lanes"] == "refuted", proof
        fault = proof["diagnostics"][0]
        assert fault["code"] == execution["diagnostics"][0]["code"] == "inactive-lane", fault
        assert replay(identity, fault["launch"], 3)["diagnostics"][0]["code"] == fault["code"]

for width in (4, 8, 32):
    for count, source, status in [(width, '(u32 1)', 0), (width+1, '(u32 1)', 3),
                                  (width+1, '(lane)', 0)]:
        program = (f'(kernel k (group {count} 1 1) (subgroup {width}) (output y i32) '
                   f'(let a (subgroup_shuffle (u32 42) {source})))')
        verdict = check(program, status)
        assert verdict['properties']['lanes'] == ('refuted' if status else 'proven'), verdict


def verdicts(answer):
    return [case['verdict'] for case in answer['cases']]


spec = options.examples / 'scale.spec.json'
answer = json.loads(run([str(scale), '--spec', str(spec)], 0))
assert answer['accepted'] and answer['properties'] == {
    p: 'proven' for p in (*PROPERTIES, 'results')} and not answer['diagnostics'], answer
assert [case['sizes'] for case in answer['cases']] == [{'n': n} for n in (1, 5, 64, 100)], answer
assert set(verdicts(answer)) == {'proven'}, answer
matmul = (options.examples / 'matmul.kernel').read_text()
answer = specified(matmul, json.loads((options.examples / 'matmul.spec.json').read_text()), 0)
assert answer['accepted'] and len(answer['cases']) > 28 and set(verdicts(answer)) == {'proven'} \
    and answer['properties']['supports'] == 'proven', answer
# Devices differ in subnormal numbers, unless the specification leaves them aside.
exact = json.loads(spec.read_text())
assert exact.pop('tiny') == 'ignored'
answer = specified(scale.read_text(), exact, 3)
error, = answer['diagnostics']
assert answer['properties']['results'] == 'refuted' and error['code'] == 'wrong-result' \
    and 'equal if no number is tiny' in error['message'], answer
# The launch shows the element, and nothing is wrong with it otherwise.
again = replay(scale.read_text(), error['launch'], 0)
element = error['element']
assert again['buffers'][element['buffer']]['values'][element['index']] == element['actual'] \
    != element['expected'], (error, again)

SUMS = '''(kernel sums (group 1 1 1)
(input x i32) (output y i32) (parameter rows u32) (parameter columns u32)
(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))
(requires (and (lt (u32 0) columns) (le (mul rows columns) (length x))))
(requires (and (le (group_count 0) rows) (le rows (length y))))
(let row (group_id 0))
(var total (i32 0))
(for k (u32 0) (sub columns (u32 1))
  (set total (add total (load x (add (mul row columns) k)))))
(store y row total))'''
sums = {'program': 'sum(x, axis=1)', 'dtype': 'i32',
        'inputs': {'x': {'shape': ['rows', 'columns']}}, 'outputs': ['y'],
        'parameters': {'rows': 'rows', 'columns': 'columns'}, 'groups': ['rows', 1, 1],
        'sizes': [{'rows': [1, 3], 'columns': [1, 4, 300]}, {'rows': 2, 'columns': 7}]}
answer = specified(SUMS, sums, 0)
assert answer['accepted'] and [case['sizes'] for case in answer['cases']] == [
    {'rows': r, 'columns': c} for r, c in
    [(1, 1), (3, 1), (1, 4), (3, 4), (1, 300), (3, 300), (2, 7)]], answer
# Sums of f32 numbers have an order, which this is not. The first cases have one
# or two terms, so that only later ones are wrong.
floats = {**sums, 'dtype': 'f32', 'tiny': 'ignored',
          'sizes': [{'rows': 2, 'columns': [1, 2, 3, 5]}]}
in_order = SUMS.replace('i32', 'f32').replace('(f32 0)', '(f32 0x0)')
answer = specified(in_order, floats, 3)
assert verdicts(answer) == ['proven', 'proven', 'proven', 'refuted'], answer
error, = answer['diagnostics']
assert error['sizes'] == {'rows': 2, 'columns': 5} and not error['places'], error
again = replay(in_order, error['launch'], 0)
assert again['buffers']['y']['values'][error['element']['index']] == error['element']['actual']
# Wrong kernels: a term too few, another row, a result that is not written, and
# one that depends on what the output held before.
for old, new, position in [
        ('(sub columns (u32 1))', '(sub columns (u32 2))', [0]),
        ('(mul row columns)', '(mul (sub (sub rows (u32 1)) row) columns)', [0]),
        ('(store y row total)', '(if (lt row (u32 1)) (then (store y row total)))', [1]),
        ('(var total (i32 0))', '(var total (load y row))', [0])]:
    assert old in SUMS
    wrong = SUMS.replace(old, new)
    answer = specified(wrong, {**sums, 'sizes': [{'rows': 2, 'columns': 4}]}, 3)
    assert answer['properties']['results'] == 'refuted' and not answer['accepted'], answer
    error, = [d for d in answer['diagnostics'] if d['code'] == 'wrong-result']
    assert error['element']['position'] == position, error
    again = replay(wrong, error['launch'], 0)
    assert again['buffers']['y']['values'][error['element']['index']] == \
        error['element']['actual'] != error['element']['expected'], (error, again)
# A loop to a number that wraps around for one column. It ends after 2^31 iterations, too
# many to follow. The place is in the loop.
endless = SUMS.replace('(sub columns (u32 1))', '(div (sub columns (u32 3)) (u32 2))').replace(
    '(set total', '(if (lt k columns) (then (set total').replace('k)))))', 'k)))))))')
answer = specified(endless, {**sums, 'sizes': [{'rows': 1, 'columns': 1}]}, 3)
error, = answer['diagnostics']
assert error['code'] == 'wrong-result' and error['verdict'] == 'unproven' \
    and 'loop limit' in error['message'] and error['places'] == [{'line': 9, 'column': 3}], answer
# A kernel that rejects a launch does not support its sizes, and the other
# properties do not depend on what a kernel computes.
answer = specified(SUMS.replace('(lt (u32 0) columns)', '(lt (u32 4) columns)'), sums, 3)
error, = answer['diagnostics']
assert error['code'] == 'unsupported-size' and error['sizes'] == {'rows': 1, 'columns': 1} \
    and 'launch' not in error and verdicts(answer) == ['refuted'] * 4 + ['proven'] * 3, answer
assert answer['properties'] == {**{p: 'proven' for p in PROPERTIES}, 'results': 'refuted'}, answer
# Buffers and parameters have the names of the specification.
for change, message in [
        ({'inputs': {'z': {'shape': ['rows', 'columns']}}, 'program': 'sum(z, axis=1)'},
         'the kernel has no input z'),
        ({'outputs': ['x']}, 'the kernel has no output x'),
        ({'parameters': {'rows': 'rows'}}, 'the specification has no parameter columns'),
        ({'parameters': {**sums['parameters'], 'n': 1}}, 'the kernel has no parameter n')]:
    answer = specified(SUMS, {**sums, **change}, 3)
    error, = answer['diagnostics']
    assert error['code'] == 'signature' and error['message'] == message, answer
    assert answer['properties']['results'] == 'refuted' and 'cases' not in answer, answer
# An index that depends on contents stays open, with its place. A difference is
# found all the same.
PICK = '''(kernel pick (group 1 1 1)
(input x i32) (input i i32) (output y i32)
(let k (convert u32 (load i (group_id 0))))
(store y (group_id 0) (load x (min k (sub (length x) (u32 1))))))'''
FIRST = 'slice(x, axis=0, start=0, stop=2)'
pick = {'program': FIRST, 'dtype': 'i32', 'inputs': {'x': {'shape': ['n']}, 'i': {'shape': [2]}},
        'outputs': ['y'], 'groups': [2, 1, 1], 'sizes': [{'n': 4}]}
answer = specified(PICK, {**pick, 'program': FIRST + ' + i * 0'}, 3)
assert answer['properties']['results'] == 'refuted', answer
zeros = PICK.replace('(load x (min k (sub (length x) (u32 1))))',
                     '(mul (i32 0) (load x (min k (sub (length x) (u32 1)))))')
answer = specified(zeros, {**pick, 'program': 'i * 0 + ' + FIRST + ' * 0'}, 3)
error, = [d for d in answer['diagnostics'] if d['code'] == 'wrong-result']
assert answer['properties']['results'] == error['verdict'] == 'unproven' and lines(error) == [4] \
    and 'depends on the contents of a buffer' in error['message'], answer
# Several results, types of their own, and extents in the program.
HALVES = '''(kernel halves (group 1 1 1)
(input x f16) (output first f32) (output rest f16) (parameter n u32)
(requires (eq (group_count 0) n))
(let i (global_id 0))
(if (lt i (length first)) (then (store first i (convert f32 (load x i))))
 (else (store rest (sub i (length first)) (load x i)))))'''
halves = {'program': ('cast(slice(x, axis=0, start=0, stop={n / 2}), f32), '
                      'slice(x, axis=0, start={n / 2}, stop={n})'), 'dtype': 'f16',
          'inputs': {'x': {'shape': ['n'], 'dtype': 'f16'}}, 'outputs': ['first', 'rest'],
          'parameters': {'n': 'n'}, 'threads': ['n', 1, 1], 'sizes': [{'n': [2, 7]}]}
answer = specified(HALVES, halves, 3)
assert answer['properties']['results'] == 'proven', answer

# The greatest number of a row, step by step with comparisons of f32 numbers. A
# program defines it by integers. A step that is not proven is in the message.
def greatest(first='(load x (u32 0))', begin=1, step='BETTER'):
    better = ('(select (lt a b) b (select (lt b a) a'
              ' (bits f32 (and (bits u32 a) (bits u32 b)))))')
    return f"""(kernel k (group 1 1 1) (input x f32) (output y f32) (parameter n u32)
(requires (and (eq (group_count 0) (u32 1)) (eq (group_count 1) (u32 1))))
(requires (and (eq (group_count 2) (u32 1)) (le (u32 1) (length y))))
(requires (and (le (u32 1) n) (le n (length x))))
(var best {first})
(for i (u32 {begin}) (sub n (u32 1))
  (let a best) (let b (load x i))
  (set best (select (or (ne a a) (ne b b)) (f32 0x7fc00000) {step.replace('BETTER', better)})))
(store y (u32 0) best))"""


row = {'program': 'max(x, axis=1)', 'dtype': 'f32', 'tiny': 'ignored',
       'inputs': {'x': {'shape': [1, 'n']}}, 'outputs': ['y'], 'parameters': {'n': 'n'},
       'threads': [1, 1, 1], 'sizes': [{'n': [1, 2, 300]}]}
assert specified(greatest(), row, 0)['accepted']
# Pi does not count, which no trial finds.
answer = specified(greatest(step='(select (eq (bits u32 b) (u32 1078530011)) a BETTER)'), row, 3)
assert verdicts(answer) == ['proven', 'unproven', 'unproven'], answer
message = answer['diagnostics'][0]['message']
assert 'whether the kernel gets that of x[0] and x[1] by' in message, message
assert '(x[1] = 3.141593) then x[0]' in message, message
# A row that begins with 0 instead of its first number.
answer = specified(greatest('(f32 0x0)', 0), {**row, 'sizes': [{'n': 200}]}, 3)
assert verdicts(answer) == ['unproven'], answer
message = answer['diagnostics'][0]['message']
assert 'where the row has x[0]' in message, message

# Specifications that are none, whatever the kernel is.
for message, change in [
        ('needs a program', {'program': 1}), ('unknown JSON field', {'seed': 1}),
        ('dtype must be', {'dtype': 'f64'}), ('tiny must be', {'tiny': True}),
        ('inputs must be', {'inputs': []}), ('needs a shape', {'inputs': {'x': {}}}),
        ('outputs must be', {'outputs': []}), ('1 results, but', {'outputs': ['y', 'z']}),
        ('either threads or groups', {'threads': [1, 1, 1]}),
        ('list of three numbers', {'groups': ['rows']}), ('1 to 2^32 - 1', {'groups': [0, 1, 1]}),
        ('list of objects', {'sizes': []}), ('natural number', {'sizes': [{'rows': -1}]}),
        ('at most 1000 cases', {'sizes': [{'rows': list(range(40)), 'columns': [1] * 40}]}),
        ('no size columns', {'sizes': [{'rows': 1}]}),
        ('nothing depends on the size n', {'sizes': [{'rows': 1, 'columns': 1, 'n': 1}]}),
        ('division by 0', {'groups': ['rows / (rows - rows)', 1, 1]}),
        ('is not closed', {'groups': ['(rows', 1, 1]}), ("unexpected ')'", {'groups': ['rows)', 1, 1]}),
        ('is missing', {'groups': ['rows +', 1, 1]}), ('no number: 3x', {'groups': ['3x', 1, 1]}),
        ('too large', {'groups': ['9223372036854775807 * 2', 1, 1]}),
        ('an integer or an expression', {'parameters': {'rows': 1.5}}),
        ('in the program is not closed', {'program': 'sum(x, axis={1)'}),
        ('axis', {'program': 'sum(x, axis=2)'})]:
    path = Path(folder.name) / 'spec.json'
    path.write_text(json.dumps({**sums, **change}))
    problem = run(['-', '--spec', str(path)], 2, SUMS)
    assert message in problem, (message, problem)

# The loop that a program follows: read the answer, mend the kernel, ask again.
answer = json.loads(run([race], 3))
error, = [d for d in answer['diagnostics'] if d['code'] == 'race']
source = Path(race).read_text().splitlines()
source.insert(error['places'][0]['line'] - 1, '  (barrier)')
assert check('\n'.join(source), 0)['accepted']
print('Check command: verdicts, codes, places, launches, results and exit status passed')
