#!/usr/bin/env python3
"""Checks what `sconeml check` says about kernels that must be right for all sizes."""
import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--cli', required=True)
parser.add_argument('--examples', type=Path,
                    default=Path(__file__).parent / '../../examples/kernels')
options = parser.parse_args()
folder = tempfile.TemporaryDirectory()
kernel = (options.examples / 'matmul.kernel').read_text()
spec = json.loads((options.examples / 'matmul.spec.json').read_text())
PROPERTIES = ('races', 'bounds', 'reads', 'loops', 'lanes', 'supports', 'results', 'general')


def check(text, specification, status, *arguments):
    with tempfile.NamedTemporaryFile('w', dir=folder.name, delete=False) as file:
        json.dump(specification, file)
    result = subprocess.run([options.cli, 'check', '-', '--spec', file.name, *arguments], input=text,
                            capture_output=True, text=True)
    assert result.returncode == status, (arguments, result)
    return result.stderr if status == 2 else json.loads(result.stdout)


def changed(old, new):
    assert kernel.count(old) == 1, old
    return kernel.replace(old, new)


INVARIANT, = [line.strip() for line in kernel.splitlines() if '(invariant' in line]
LINE = kernel[:kernel.index(INVARIANT)].count('\n') + 1


def proven():
    answer = check(kernel, spec, 0)
    assert answer['accepted'] and not answer['diagnostics'] \
        and answer['properties'] == {p: 'proven' for p in PROPERTIES}, answer
    # The answer is a certificate for this too.
    path = Path(folder.name) / 'proof.json'
    path.write_text(json.dumps(answer))
    assert check(kernel, spec, 0, '--certificate', str(path)) == answer


def only_general(text, message, line):
    """The kernel is right for all sizes that are tried, but this shows nothing about others."""
    answer = check(text, spec, 3)
    error, = answer['diagnostics']
    assert answer['properties'] == {**{p: 'proven' for p in PROPERTIES}, 'general': 'unproven'}, answer
    assert error['code'] == 'general-result' and error['verdict'] == 'unproven' \
        and message in error['message'] and error['places'][0]['line'] == line, (message, answer)
    # Without this demand it is accepted.
    assert check(text, {**spec, 'general': False}, 0)['accepted']


def without():
    only_general(changed('      ' + INVARIANT + '\n', ''), 'has no invariant', LINE + 3)


def false():
    only_general(changed(INVARIANT, INVARIANT.replace('(row column)', '(column row)')),
                 'cannot show that this invariant holds', LINE)


def weak():
    only_general(changed(INVARIANT, '(invariant (le t k))'), 'the right number to c', LINE + 4)


def wrong():
    # A proof for all sizes is not tried if a size is refuted.
    answer = check(changed('(add total (mul left right))', '(sub total (mul left right))'), spec, 3)
    assert answer['properties'] == {**{p: 'proven' for p in PROPERTIES}, 'results': 'refuted',
                                    'general': 'unproven'}, answer
    assert [d['code'] for d in answer['diagnostics']] == ['wrong-result'], answer


def mutations():
    # Sizes that overlook errors do no harm, since each change needs a proof.
    blind = {**spec, 'sizes': [{'m': 1, 'k': 1, 'n': 1}], 'supports': {s: [1, 40] for s in 'mkn'}}
    answer = check(kernel, blind, 0, '--mutations', '60')
    assert answer['mutations']['weak'] == 0 and answer['mutations']['rejected'] > 20, answer


def launch():
    # Invariants change nothing about what a kernel does.
    def run(text):
        path = Path(folder.name) / 'launch.json'
        path.write_text(json.dumps({
            'groups': [1, 1, 1], 'parameters': {'m': 1, 'k': 2, 'n': 1},
            'buffers': {'a': {'values': ['0x3f800000', '0x40000000']},
                        'b': {'values': ['0x40400000', '0x40800000']}, 'c': {'length': 1}}}))
        result = subprocess.run([options.cli, 'check', '-', '--launch', str(path)], input=text,
                                capture_output=True, text=True, check=True)
        return json.loads(result.stdout)
    answer = run(kernel)
    assert answer['buffers']['c']['values'] == ['0x41300000'], answer
    assert run(changed(INVARIANT, '')) == answer == run(changed(INVARIANT, '(invariant (bool false))'))


def exact():
    text = (options.examples / 'matmul-exact.kernel').read_text()
    strict = json.loads((options.examples / 'matmul-exact.spec.json').read_text())
    # Isolate the general proof from the fixed examples. Even a change
    # hidden at those sizes must fail at the induction step.
    assert check(text, strict, 0)['properties'] == {p: 'proven' for p in PROPERTIES}
    for old, new in [
            ('mask) adjust', 'mask) (u32 0)'),
            ('(mul left right)', '(mul x right)'),
            ('(add total product)', '(fma left right total)')]:
        assert text.count(old) == 1
        bad = text.replace(old, new)
        small = {**strict, 'supports': {name: [1, 5] for name in 'mnk'},
                 'sizes': [{'m': 1, 'n': 1, 'k': 1}]}
        answer = check(bad, small, 3)
        assert not answer['accepted'] and answer['properties']['general'] != 'proven', answer
    # This shape exceeds the work budget for automatic sampling.
    hidden = '(and (eq k (u32 257)) (and (eq m (u32 257)) (eq n (u32 257))))'
    broken = text.replace('mask) adjust', f'mask) (select {hidden} (u32 0) adjust)')
    answer = check(broken, strict, 3)
    assert answer['properties']['results'] == 'proven' and answer['properties']['general'] == 'unproven', answer


def errors():
    for message, change in [
            ('true or false', {'general': 'yes'}), ('names no size', {'program': 'matmul(a, b) * {m}.0'}),
            ('tiny', {'tiny': 'wrong'})]:
        problem = check(kernel, {**spec, **change}, 2)
        assert message in problem, (message, problem)
    problem = check(kernel, {k: v for k, v in spec.items() if k != 'supports'}, 2)
    assert 'needs supports' in problem, problem
    for text, message in [
            (changed('(set total (add total', '(invariant (bool true)) (set total (add total'), 'statement'),
            (changed('(let row (global_id 1))', '(let row (partial u32 c () (u32 0)))'), 'only for invariants'),
            (changed(INVARIANT, '(invariant t)'), 'bool'),
            (changed('(partial f32 c', '(partial f32 a'), 'output')]:
        answer = check(text, spec, 3)
        assert not answer['accepted'] and message in answer['diagnostics'][0]['message'], (message, answer)


with ThreadPoolExecutor(3) as pool:
    for done in [pool.submit(f) for f in (proven, without, false, weak, wrong, mutations, launch, exact, errors)]:
        done.result()
print('Results for all sizes on the command line passed')
