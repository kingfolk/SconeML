#!/usr/bin/env python3
"""Runs the commands of test/abi/answers-1.0.json, which version 1.0 of `sconeml` accepts. Every
later version gives the same answers. It may add fields to them, and nothing else.

In the answers, <version>, <number>, <text>, <boolean>, <object> and <list> stand for any value of
this kind, and {"<each>": x} for a list of one or more x. docs/compatibility.md lists the commands."""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANY = {'<version>': lambda v: isinstance(v, str) and re.match(r'\d+\.\d+\.\d+', v),
       '<number>': lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
       '<text>': lambda v: isinstance(v, str) and v, '<boolean>': lambda v: isinstance(v, bool),
       '<object>': lambda v: isinstance(v, dict), '<list>': lambda v: isinstance(v, list)}


def difference(expected, found, place='answer'):
    """The first place where an answer lacks something, or None."""
    if isinstance(expected, str) and expected in ANY:
        return None if ANY[expected](found) else f'{place}: {found!r} is no {expected}'
    if isinstance(expected, dict) and list(expected) == ['<each>']:
        if not isinstance(found, list) or not found:
            return f'{place}: {found!r} is no list with elements'
        expected = [expected['<each>']] * len(found)
    if type(expected) is not type(found):
        return f'{place}: {found!r} instead of {expected!r}'
    if isinstance(expected, dict):
        for name, value in expected.items():
            if name not in found:
                return f'{place}: no field {name}'
            if problem := difference(value, found[name], f'{place}.{name}'):
                return problem
        return None
    if isinstance(expected, list):
        if len(expected) != len(found):
            return f'{place}: {len(found)} values instead of {len(expected)}'
        return next((p for i, (a, b) in enumerate(zip(expected, found)) if (p := difference(a, b, f'{place}[{i}]'))), None)
    return None if expected == found else f'{place}: {found!r} instead of {expected!r}'


def run(cli, case, backend=None):
    """A message about what differs, or None."""
    with tempfile.TemporaryDirectory(prefix='sconeml-answers-') as folder:
        for name, content in case['files'].items():
            (Path(folder) / name).write_text(content if isinstance(content, str) else json.dumps(content), encoding='utf-8')
        arguments = case['arguments'] + (['--backend', backend] if backend else [])
        result = subprocess.run([cli, *arguments], cwd=folder, capture_output=True, text=True)
    name = case['name'] + (f' ({backend})' if backend else '')
    if result.returncode != case['status']:
        return f'{name}: status {result.returncode} instead of {case["status"]}\n{result.stdout}{result.stderr}'
    if 'answer' not in case:
        return None if not result.stdout and result.stderr else f'{name}: expected a message on stderr alone'
    expected = {**case['answer'], **({'backend': backend} if backend else {})}
    found = json.loads(result.stdout)
    problem = difference(expected, found)
    return problem and f'{name}: {problem}\n{json.dumps(found)}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', required=True)
    parser.add_argument('--require-metal', action='store_true')
    a = parser.parse_args()
    root = Path(__file__).resolve().parent.parent.parent
    cases = json.loads((root / 'test/abi/answers-1.0.json').read_text(encoding='utf-8'))
    cli = str(Path(a.cli).resolve())
    metal = json.loads(subprocess.run([cli, '--capabilities'], capture_output=True, text=True, check=True).stdout)['metalAvailable']
    if a.require_metal and not metal:
        sys.exit('Metal is required, but there is no device')
    listed = re.findall(r'^\| ([^|`]+) \| `sconeml', (root / 'docs/compatibility.md').read_text(encoding='utf-8'), re.M)
    names = [case['name'] for case in cases]
    if listed != names or len(set(names)) != len(names):
        sys.exit(f'docs/compatibility.md lists {listed}, but the answers are {names}')
    runs = [(cli, case, backend) for case in cases if metal or not case.get('metal')
            for backend in ((['cpu'] + ['metal', 'resident', 'optimized'] * metal) if case.get('backends') else [None])]
    with ThreadPoolExecutor(4) as pool:
        problems = [p for p in pool.map(lambda r: run(*r), runs) if p]
    if problems:
        sys.exit('\n'.join(problems))

    # The comparison allows new fields and finds every other change.
    old = {'a': [1, {'b': 'x'}], 'n': '<number>', 't': True}
    for new, same in [({'a': [1, {'b': 'x', 'c': 0}], 'n': 2.5, 't': True, 'more': None}, True),
                      ({'a': [1, {'b': 'y'}], 'n': 1, 't': True}, False), ({'a': [1, {}], 'n': 1, 't': True}, False),
                      ({'a': [1], 'n': 1, 't': True}, False), ({'a': [1, {'b': 'x'}], 'n': '1', 't': True}, False),
                      ({'a': [1, {'b': 'x'}], 'n': 1, 't': 1}, False), ({'a': [1, {'b': 'x'}], 'n': True, 't': True}, False)]:
        assert (difference(old, new) is None) == same, new
    for new, same in [([1, 2], True), ([1, 'x'], False), ([], False), (1, False)]:
        assert (difference({'<each>': '<number>'}, new) is None) == same, new
    print(f'Answers of 1.0: {len(cases)} commands and {len(runs)} runs passed; Metal={metal}')


if __name__ == '__main__':
    main()
