#!/usr/bin/env python3
"""Checks which answers the program solver_cache keeps, with a stand-in for z3."""
import argparse
import hashlib
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--cache', type=Path, required=True)
options = parser.parse_args()

for size in [*range(130), 1000, 100000]:
    data = bytes(i * 7 % 256 for i in range(size))
    digest = subprocess.run([options.cache, '--sha256'], input=data, capture_output=True, check=True)
    assert digest.stdout.decode().strip() == hashlib.sha256(data).hexdigest(), size

temporary = tempfile.TemporaryDirectory()
folder = Path(temporary.name)
answers = folder / 'answers'
calls = folder / 'calls'


def solver(name, version):
    """A program that says what the script tells it to, and counts its calls."""
    path = folder / name
    path.write_text(f"""#!/bin/sh
if [ "$1" = --version ]; then echo "{version}"; exit 0; fi
echo call >>"{calls}"
. /dev/stdin
""")
    path.chmod(0o700)
    return path


first = solver('first', 'Z3 version 1')


def ask(script, *arguments, program=first, **variables):
    """The answer, its status, and whether the solver ran."""
    calls.write_text('')
    env = {k: v for k, v in os.environ.items() if not k.startswith('SCONEML_Z3')}
    env.update({'SCONEML_Z3_PROGRAM': str(program), 'SCONEML_Z3_CACHE': str(answers), **variables})
    result = subprocess.run([options.cache, *arguments], input=script, text=True, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return result.stdout, result.returncode, bool(calls.read_text())


# The same question is asked once.
for script, text in [('echo unsat', 'unsat\n'), ('echo sat; echo "((x #x01))"', 'sat\n((x #x01))\n'),
                     ('echo unsat; echo sat', 'unsat\nsat\n')]:
    assert ask(script, '-in') == (text, 0, True)
    assert ask(script, '-in') == (text, 0, False)
# Another script, other arguments or another version make another question.
assert ask('echo unsat ', '-in')[2]
assert ask('echo unsat', '-in', '-T:5')[2]
assert ask('echo unsat', '-i', 'n')[2]
second = solver('second', 'Z3 version 2')
assert ask('echo unsat', '-in', program=second)[2]
assert not ask('echo unsat', '-in', program=second)[2]
same = solver('same', 'Z3 version 1')
assert not ask('echo unsat', '-in', program=same)[2]
# A program that was replaced says its version again.
solver('same', 'Z3 version 3.0')
assert ask('echo unsat', '-in', program=same)[2]
# What is not decided is asked again, also if only one answer is missing.
for script, status in [('echo unknown', 0), ('echo timeout', 0), ('echo unsat; echo unknown', 0),
                       ('echo unsat; echo timeout', 0), ('echo unsat; exit 1', 1), ('true', 0),
                       ('echo unsupported; echo unsat', 0), ('printf unsat', 0),
                       ('echo unsat; echo \'(error "line 1")\'', 0),
                       ('echo unsat; echo \'(error "line 1")\' >&2', 0),
                       ('echo unsat; kill -9 $$', 1)]:
    once = ask(script, '-in')
    assert once[1:] == (status, True), (script, once)
    assert ask(script, '-in') == once, script
# On request the solver always runs, and its answer replaces the one before.
marker = folder / 'marker'
script = f'if [ -e "{marker}" ]; then echo sat; else echo unsat; fi'
assert ask(script)[0] == 'unsat\n'
marker.touch()
assert ask(script) == ('unsat\n', 0, False)
assert ask(script, SCONEML_Z3_CACHE_REFRESH='1') == ('sat\n', 0, True)
assert ask(script) == ('sat\n', 0, False)
# A damaged answer is no answer.
for file in answers.iterdir():
    if not file.name.startswith('version-'):
        file.write_text('uns')
assert ask('echo unsat', '-in') == ('unsat\n', 0, True)
assert ask('echo unsat', '-in') == ('unsat\n', 0, False)
# Many at once leave whole files only.
with ThreadPoolExecutor(8) as pool:
    assert set(r[:2] for r in pool.map(lambda _: ask('echo unsat; echo unsat'), range(32))) == {
        ('unsat\nunsat\n', 0)}
assert not list(answers.glob('*.partial'))
# Errors look like those of a solver that is missing.
assert ask('echo unsat', program='/missing/z3')[1] == 127
assert ask('echo unsat', program=first, SCONEML_Z3_CACHE='')[1] == 1
print('solver cache: decided answers are kept, others are asked again')
