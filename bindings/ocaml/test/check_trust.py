#!/usr/bin/env python3
"""Runs the tests of the assumptions in docs/trusted-base.md, and compares them with the table.

Every assumption names tests that exist, and every test of trust_contracts.ml is in the table.
"""
import argparse
import pathlib
import re
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--tests', required=True, help='the built trust_contracts.exe')
p.add_argument('checker')
p.add_argument('--require-metal', action='store_true')
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[3]
rows = re.findall(r'^\| (A\d+) \| (.+) \| (.+) \|$', (root / 'docs/trusted-base.md').read_text(), re.M)
if [name for name, _, _ in rows] != [f'A{i+1}' for i in range(len(rows))] or not rows:
    raise SystemExit('the assumptions are not numbered in order')
named = set()
for name, _, tests in rows:
    places = re.findall(r'`([^`]+)` in `([^`]+)`', tests)
    if not places:
        raise SystemExit(f'{name} has no test')
    for test, path in places:
        file = root / path
        if not file.is_file() or not re.search(rf'(?<!\w){re.escape(test)}(?!\w)', file.read_text()):
            raise SystemExit(f'{name}: no {test} in {path}')
        if file.name == 'trust_contracts.ml':
            named.add(test)
command = [a.tests, a.checker] + ['--require-metal'] * a.require_metal
run = subprocess.run(command, text=True, stdout=subprocess.PIPE)
print(run.stdout, end='')
if run.returncode:
    raise SystemExit(run.returncode)
passed = set(re.findall(r'^(\w+) passed$', run.stdout, re.M)) - {'only_proofs'}
missing = named - passed - (set() if a.require_metal else {'metal_forms', 'agreement'})
if missing or passed - named:
    raise SystemExit(f'not run: {sorted(missing)}, not in the table: {sorted(passed - named)}')
print(f'All {len(rows)} assumptions have a test')
