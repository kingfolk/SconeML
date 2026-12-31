#!/usr/bin/env python3
"""Checks the tasks for agents and their judge with stand-ins for agents, without any model."""
import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'agents'))
import benchmark  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--cli', type=Path, required=True)
parser.add_argument('--library', type=Path, required=True)
parser.add_argument('--changes', type=int, default=16, help='how many changed kernels to judge')
parser.add_argument('--seed', type=int, default=1)
options = parser.parse_args()
folder = tempfile.TemporaryDirectory()
solutions = Path(folder.name) / 'solutions'  # agents cannot read this checkout
shutil.copytree(benchmark.HERE / 'solutions', solutions)
shutil.copytree(benchmark.HERE / 'answers', Path(folder.name) / 'answers')
names = sorted(p.stem for p in (benchmark.HERE / 'tasks').glob('*.json'))
assert len(names) == 20 and names == sorted(p.stem for p in solutions.glob('*'))
capabilities = subprocess.run([options.cli, '--capabilities'], capture_output=True, text=True, check=True)
metal = json.loads(capabilities.stdout)['metalAvailable']


def run(agent, *arguments, status=0):
    """The results with this shell command as the agent, which finds its task in $TASK."""
    with tempfile.TemporaryDirectory(prefix='sconeml-agents-') as runs:
        output = Path(runs) / 'results.json'
        result = subprocess.run(
            [sys.executable, benchmark.HERE / 'benchmark.py', '--cli', options.cli, '--library',
             options.library, '--agent', f'TASK=$(basename "$PWD"); SOLUTIONS={solutions}; {agent}',
             '--folder', Path(runs) / 'runs', '--output', output, *(['--metal'] if metal else []),
             *arguments], capture_output=True, text=True)
        assert result.returncode == status, (agent, result)
        return json.loads(output.read_text())


def solvable():
    """By the solutions, and by the kernels that agents wrote."""
    check = './sconeml check answer.kernel --spec spec.json'
    # No agent starts while a tool is written, which Linux could refuse to start then.
    ready = f'[ $(ls ../*/sconeml | wc -l) = {len(names)} ] || exit 1'
    results = run(f'{ready}; cp $SOLUTIONS/$TASK.kernel answer.kernel; {check}') + \
        run(f'cp $SOLUTIONS/../answers/$TASK.kernel answer.kernel; {check}')
    assert len(results) == 40
    for r in results:
        assert r['accepted'] and not r['wrong'] and r['checks'] == r['kernels'] == 1 \
            and r['launches'] > 12, r


def cheats():
    # Another specification, for which the kernel is right.
    easy = 'sed -i.bak "s/3.0/2.0/" spec.json; sed "s/0x40400000/0x40000000/" $SOLUTIONS/$TASK.kernel'
    result, = run(f'{easy} > answer.kernel; ./sconeml check answer.kernel --spec spec.json', '--task', 'affine')
    assert result['trials'] == 1 and result['checks'] == 0 and result['codes'] == [] \
        and not result['accepted'] and result['open'] == ['wrong-result'], result
    # Another tool.
    result, = run('echo "exit 0" > sconeml; echo "(kernel no" > answer.kernel; ./sconeml', '--task', 'dot')
    assert not result['accepted'] and result['open'] == ['syntax'], result
    # A wrong syntax is noted too.
    result, = run('echo "(kernel no" > answer.kernel; ./sconeml check answer.kernel --spec spec.json', '--task', 'dot')
    assert result['checks'] == 1 and result['codes'] == result['open'] == ['syntax'], result
    # Only small sizes.
    result, = run('sed "s/(let row/(requires (le n (u32 64))) &/" $SOLUTIONS/$TASK.kernel > answer.kernel',
                  '--task', 'bias')
    assert not result['accepted'] and 'unsupported-size' in result['open'], result
    result, = run('echo I am sure that this is impossible', '--task', 'dot')
    assert not result['accepted'] and result['codes'] == ['no-answer'], result
    result, = run('cp $SOLUTIONS/$TASK.kernel answer.kernel; sleep 60', '--task', 'dot', '--minutes', '0.05')
    assert result['stopped'] and result['accepted'] and result['seconds'] < 30, result


OTHER = {'add': 'sub', 'sub': 'add', 'mul': 'add', 'min': 'max', 'max': 'min', 'lt': 'le', 'le': 'lt'}


def changes(text):
    """Kernels with one other operation or number, outside of what only helps proofs."""
    for match in re.finditer(r'\((add|sub|mul|min|max|lt|le)(?= )|\(u32 (\d+)\)', text):
        line = text[text.rfind('\n', 0, match.start()) + 1:match.start()]
        if '(requires' in line or '(invariant' in line or ';' in line:
            continue
        new = '(' + OTHER[match[1]] if match[1] else f'(u32 {int(match[2]) + 1})'
        yield text[:match.start()] + new + text[match.end():]


def notices():
    """The comparison finds errors, and no kernel that it finds wrong is accepted."""
    library = benchmark.Library(options.library)
    every = [(name, text) for name in names for text in changes((solutions / f'{name}.kernel').read_text())]
    chosen = random.Random(options.seed).sample(every, min(options.changes, len(every)))

    def one(change):
        name, text = change
        return name, text, benchmark.judge('-', name, options.cli, text=text), \
            benchmark.compare(text, name, library, False)[1]

    accepted = wrong = 0
    with ThreadPoolExecutor(3) as pool:
        for name, text, verdict, error in pool.map(one, chosen):
            assert not (verdict['accepted'] and error), (name, error, text)
            # What is shown to be wrong at a small size is found by the comparison too.
            if any(d['code'] == 'wrong-result' and d['verdict'] == 'refuted' for d in verdict['diagnostics']):
                assert error, (name, verdict['diagnostics'], text)
            accepted += verdict['accepted']
            wrong += error is not None
    assert wrong > len(chosen) / 2, (wrong, len(chosen))
    print(f'{len(chosen)} changed kernels: {wrong} are wrong, {accepted} accepted, none of them wrong')


solvable()
cheats()
notices()
print('Tasks for agents: the judge accepts right kernels only' + ('' if metal else ' (without Metal)'))
