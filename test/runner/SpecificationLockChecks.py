#!/usr/bin/env python3
"""Checks that `sconeml check` does not accept kernels that only seem to meet a specification:
those that support fewer sizes, are right only where someone looks, or come with another
specification or certificate. Also finds specifications that overlook errors."""
import argparse
import copy
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--cli', required=True)
parser.add_argument('--examples', type=Path,
                    default=Path(__file__).parent / '../../examples/kernels')
options = parser.parse_args()
folder = tempfile.TemporaryDirectory()


def write(name, content):
    path = Path(folder.name) / name
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return str(path)


def run(kernel, status, *arguments):
    result = subprocess.run([options.cli, 'check', '-', *arguments], input=kernel,
                            capture_output=True, text=True)
    assert result.returncode == status, (arguments, result)
    return result.stderr if status == 2 else json.loads(result.stdout)


def check(kernel, specification, status, *arguments):
    return run(kernel, status, '--spec', write('spec.json', specification), *arguments)


def codes(answer):
    return [d['code'] for d in answer['diagnostics']]


# The sum of n integers in blocks of four, and of those that are left.
TOTAL = '''(kernel total (group 1 1 1)
  (input x i32)
  (output y i32)
  (parameter n u32)
  (requires (and (le (u32 1) n) (le n (length x))))
  (requires (le (u32 1) (length y)))
  (requires (and (eq (group_count 0) (u32 1))
                 (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1)))))
  (var sum (i32 0))
  (let blocks (div n (u32 4)))
  (if (lt (u32 0) blocks) (then
    (for b (u32 0) (sub blocks (u32 1))
      (let i (mul b (u32 4)))
      (let left (add (load x i) (load x (add i (u32 1)))))
      (let right (add (load x (add i (u32 2))) (load x (add i (u32 3)))))
      (set sum (add sum (add left right))))))
  (let rest (rem n (u32 4)))
  (if (lt (u32 0) rest) (then
    (for i (sub n rest) (sub n (u32 1))
      (set sum (add sum (load x i))))))
  (store y (u32 0) sum))'''
SPEC = {'program': 'sum(x, axis=0)', 'dtype': 'i32', 'inputs': {'x': {'shape': ['n']}},
        'outputs': [{'name': 'y', 'shape': []}], 'parameters': {'n': 'n'}, 'threads': [1, 1, 1],
        'sizes': [{'n': [1, 2, 3, 4, 5, 6, 7, 8, 9]}], 'supports': {'n': [1, 1000000]}}
STORE = '(store y (u32 0) sum)'
REQUIRES = '(requires (le (u32 1) (length y)))'
assert STORE in TOTAL and REQUIRES in TOTAL


def when(condition):
    return TOTAL.replace(STORE, f'(if {condition} (then {STORE}))')


answer = check(TOTAL, SPEC, 0)
assert answer['accepted'] and answer['properties']['supports'] == 'proven', answer
fixed = [c['sizes'] for c in answer['cases'] if not c.get('sampled')]
sampled = [c['sizes']['n'] for c in answer['cases'] if c.get('sampled')]
assert fixed == [{'n': n} for n in range(1, 10)] and len(set(sampled)) == len(sampled) >= 10 \
    and all(9 < n <= 1000000 for n in sampled), answer
assert answer['digests'] == {
    'kernel': hashlib.sha256(TOTAL.encode()).hexdigest(),
    'specification': hashlib.sha256(json.dumps(SPEC).encode()).hexdigest()}, answer
# Other texts are tried on other sizes, but the same one always on the same.
assert check(TOTAL, SPEC, 0) == answer
other = check(TOTAL + '\n', SPEC, 0)
assert sampled != [c['sizes']['n'] for c in other['cases'] if c.get('sampled')], other

# Kernels that accept fewer sizes than they must. The first case may still pass.
for condition, least in [('(le n (u32 100))', 101), ('(ne n (u32 977))', 977),
                         ('(eq (rem n (u32 2)) (u32 1))', 2), ('(lt n (u32 999999))', 999999),
                         ('(le (mul n (u32 2)) (length x))', 1),
                         ('(or (lt n (u32 5000)) (lt (u32 6000) n))', 5000),
                         ('(lt (mul n n) (u32 1000000))', 1000)]:
    narrow = TOTAL.replace(REQUIRES, f'{REQUIRES} (requires {condition})')
    answer = check(narrow, SPEC, 3)
    error = answer['diagnostics'][0]
    assert answer['properties']['supports'] == 'refuted' and error['code'] == 'unsupported-size' \
        and error['sizes'] == {'n': least} and 'does not meet the requirement' in error['message'] \
        and error['places'], (condition, answer)
# Requirements that all these launches meet are fine.
for condition in ('(le n (u32 1000000))', '(le (div n (u32 4)) (length x))',
                  '(or (lt n (u32 5000)) (lt (u32 4998) n))'):
    answer = check(TOTAL.replace(REQUIRES, f'{REQUIRES} (requires {condition})'), SPEC, 0)
    assert answer['properties']['supports'] == 'proven', (condition, answer)
# Buffers of other types than the kernel sees must hold whole elements.
PAIRS = '''(kernel copy (group 1 1 1) (input x i32x2) (output y i32x2)
  (requires (le (global_count 0) (min (length x) (length y))))
  (requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))
  (store y (global_id 0) (load x (global_id 0))))'''
pairs = {'program': 'x + 0', 'dtype': 'i32', 'inputs': {'x': {'shape': ['2 * h']}},
         'outputs': [{'name': 'y', 'shape': ['2 * h']}], 'threads': ['h', 1, 1],
         'sizes': [{'h': [1, 4]}], 'supports': {'h': [1, 5000]}}
assert check(PAIRS, pairs, 0)['accepted']
odd = json.loads(json.dumps(pairs).replace('2 * h', 'h'))
odd.update(threads=['(h + 1) / 2', 1, 1], sizes=[{'h': [2, 4]}])
answer = check(PAIRS, odd, 3)
assert answer['properties']['supports'] == 'refuted' and answer['diagnostics'][0]['sizes'] == {'h': 1} \
    and 'whole elements' in answer['diagnostics'][0]['message'], answer

# Kernels that are right for the sizes in the specification, but not for others. A
# certain size stands in the kernel. The launch shows the error.
for condition, wrong in [('(lt n (u32 10))', lambda n: n >= 10), ('(ne n (u32 977))', lambda n: n == 977),
                         ('(lt n (u32 300000))', lambda n: n >= 300000),
                         ('(ne (rem n (u32 5000)) (u32 4999))', lambda n: n % 5000 == 4999)]:
    answer = check(when(condition), SPEC, 3)
    error, = answer['diagnostics']
    assert answer['properties'] == {**{p: 'proven' for p in answer['properties']},
                                    'results': 'refuted'}, answer
    assert error['code'] == 'wrong-result' and wrong(error['sizes']['n']), (condition, answer)
    assert all((c['verdict'] == 'refuted') == wrong(c['sizes']['n']) for c in answer['cases']), answer
# Nor may the contents of a buffer decide.
answer = check(when('(ne (load x (u32 0)) (i32 123456789))'), SPEC, 3)
error, = answer['diagnostics']
assert error['code'] == 'wrong-result' and error['launch']['buffers']['x']['values'] == \
    {'0': 123456789}, answer
# Kernels without effect, also if the output already has the right contents.
EMPTY = TOTAL[:TOTAL.index('  (var sum')] + ')'
answer = check(EMPTY, SPEC, 3)
assert answer['properties'] == {**{p: 'proven' for p in answer['properties']},
                                'results': 'refuted'}, answer
answer = check(EMPTY, {**SPEC, 'program': 'sum(x, axis=0) * 0'}, 3)
assert codes(answer) == ['wrong-result'] and answer['diagnostics'][0]['element']['expected'] == 0, answer

# Specifications that overlook errors. Those of the rest need a size that is not a
# multiple of four. Every one of them is a kernel that is wrong for that size.
blind = {k: v for k, v in SPEC.items() if k != 'supports'}
blind['sizes'] = [{'n': [4, 8, 16]}]
assert check(TOTAL, blind, 0)['accepted']
answer = check(TOTAL, blind, 3, '--mutations', '200')
count = answer['mutations']
assert count['weak'] >= 3 and count['tried'] == count['weak'] + count['rejected'] + count['equal'], answer
assert set(answer['properties'].values()) == {'proven'} and not answer['accepted'], answer
assert codes(answer) == ['weak-specification'] * 3, answer
for error in answer['diagnostics']:
    assert error['sizes']['n'] % 4 and error['mutant'] != TOTAL and error['places'][0]['line'] > 16, error
    launch = write('launch.json', error['launch'])
    values = run(error['mutant'], 0, '--launch', launch)['buffers']['y']['values']
    right = run(TOTAL, 0, '--launch', launch)['buffers']['y']['values']
    assert values == [error['element']['actual']] != right == [error['element']['expected']], error
for enough in (SPEC, {**blind, 'sizes': [{'n': list(range(1, 10))}]}):
    answer = check(TOTAL, enough, 0, '--mutations', '200')
    assert answer['mutations']['weak'] == 0 and answer['mutations']['rejected'] > 30, answer
# A few changes are fewer, and a kernel that is wrong itself has none.
assert check(TOTAL, SPEC, 0, '--mutations', '7')['mutations']['tried'] == 7
assert 'mutations' not in check(EMPTY, SPEC, 3, '--mutations', '7')

# The digest of a specification holds it in place.
digest = hashlib.sha256(json.dumps(SPEC).encode()).hexdigest()
assert check(TOTAL, SPEC, 0, '--spec-digest', digest)['accepted']
easier = {**blind, 'program': 'sum(x, axis=0) * 0', 'sizes': [{'n': 1}]}
wrong = when('(lt n (u32 1))').replace(STORE, f'{STORE}) (else (store y (u32 0) (i32 0))')
assert check(wrong, easier, 0)['accepted']
answer = check(wrong, easier, 3, '--spec-digest', digest)
assert codes(answer) == ['changed-specification'] and 'properties' not in answer, answer

# An answer is a certificate. Whoever has the same files can prove it again.
certificate = check(TOTAL, SPEC, 0, '--mutations', '20')
assert check(TOTAL, SPEC, 0, '--certificate', write('proof.json', certificate)) == certificate


def forged(kernel, specification, change, status=3):
    claims = copy.deepcopy(certificate)
    change(claims)
    return check(kernel, specification, status, '--certificate', write('proof.json', claims))


def about(kernel, specification):
    def change(claims):
        claims['digests'] = {
            'kernel': hashlib.sha256(kernel.encode()).hexdigest(),
            'specification': hashlib.sha256(json.dumps(specification).encode()).hexdigest()}
    return change


def nothing(claims):
    pass


for message, answer in [
        ('about another kernel', forged(EMPTY, SPEC, nothing)),
        ('about another specification', forged(TOTAL, blind, nothing)),
        ('does not say', forged(TOTAL, SPEC, lambda c: c.update(accepted=False))),
        ('not an answer', forged(TOTAL, SPEC, lambda c: c.pop('digests'))),
        ('has no specification', forged(TOTAL, SPEC, lambda c: c['digests'].pop('specification'))),
        ('has a specification', run(TOTAL, 3, '--certificate', write('proof.json', certificate)))]:
    assert codes(answer) == ['certificate'] and message in answer['diagnostics'][0]['message'] \
        and not answer['accepted'] and 'properties' not in answer, (message, answer)
# Claims are not believed: those of a wrong kernel, of a weak specification, and of a size
# at which nobody else would look.
answer = forged(EMPTY, SPEC, about(EMPTY, SPEC))
assert codes(answer) == ['wrong-result'], answer
answer = forged(TOTAL, blind, lambda c: (about(TOTAL, blind)(c), c['mutations'].update(tried=200)))
assert 'weak-specification' in codes(answer), answer
answer = forged(TOTAL, SPEC, lambda c: c['cases'].append({'sizes': {'n': 4321}}), 0)
assert {'sizes': {'n': 4321}, 'verdict': 'proven', 'sampled': True} in answer['cases'], answer
assert 'has no sizes' in forged(TOTAL, SPEC, lambda c: c['cases'].append({}), 2)

# Statements about support that are none.
for message, change in [
        ('must be an object', {'supports': []}), ('no range for n', {'supports': {}}),
        ('least and the greatest', {'supports': {'n': 5}}),
        ('least and the greatest', {'supports': {'n': [5, 1]}}),
        ('least and the greatest', {'supports': {'n': [1, 2, 3]}}),
        ('least and the greatest', {'supports': {'n': [1, 2 ** 32]}}),
        ('depends on the size m', {'supports': {'n': [1, 2], 'm': [1, 2]}}),
        ('needs outputs with shapes', {'outputs': ['y']}),
        ('another shape', {'outputs': [{'name': 'y', 'shape': [1]}]}),
        ('needs a shape', {'outputs': [{'name': 'y'}]}),
        ('supports includes n = ', {'program': 'sum(reshape(x, shape=[{n / 2}, 2]), axis=0)',
                                    'outputs': [{'name': 'y', 'shape': [2]}],
                                    'sizes': [{'n': [2, 4]}]}),
        ('has no element', {'program': 'x', 'outputs': [{'name': 'y', 'shape': ['n']}],
                            'sizes': [{'n': 0}]})]:
    problem = check(TOTAL, {**SPEC, **change}, 2)
    assert message in problem, (message, problem)
print('Specification locks: support, samples, changes, digests and certificates passed')
