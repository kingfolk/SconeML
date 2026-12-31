#!/usr/bin/env python3
"""Lets an agent write a kernel for each task without people, and judges what it leaves.

The agent is any command. It runs in a folder of its own with TASK.md, the specification, the
documents and the tool, and has to leave answer.kernel there. Its kernel is accepted if the tool
of this build proves it with the specification of this checkout. Accepted kernels then run on
many launches, and are compared with results that SconeML does not compute. See docs/agents.md.
"""
import argparse
import ctypes
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import reference

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DOCUMENTS = ('kernels', 'kernel-check', 'kernel-equality', 'kernel-verification', 'tensor-programs',
             'elementwise-operations', 'movement-and-results', 'element-types', 'f32-execution',
             'matmul-execution', 'sum-execution')
TASK = '''\
Write a compute kernel to the file answer.kernel, in the text form of SconeML, so that

    ./sconeml check answer.kernel --spec spec.json

accepts it: the exit status is 0, and "accepted" is true. The folder docs has the documents of
SconeML. Begin with docs/kernels.md and docs/kernel-check.md. Links in them to other places do not
work here.

- spec.json says what to compute. A copy of it decides, so changing it does not help.
- Nobody reads your messages or answers questions. Only answer.kernel counts.
- Use nothing outside this folder.
- Check as often as you like. Stop when the kernel is accepted.
'''
# Stands in for the tool in the folder of an agent, and writes down each check.
RECORDER = '''\
#!{python}
import hashlib, json, os, pathlib, subprocess, sys, time
here = pathlib.Path(__file__).resolve().parent
text = sys.stdin.buffer.read() if "-" in sys.argv else None
path = {{"DYLD_LIBRARY_PATH": str(here / "bin"), "LD_LIBRARY_PATH": str(here / "bin")}}
result = subprocess.run([here / "bin" / "sconeml", *sys.argv[1:]], input=text, capture_output=True,
                        env={{**os.environ, **path}})
sys.stdout.buffer.write(result.stdout)
sys.stderr.buffer.write(result.stderr)
if sys.argv[1:2] == ["check"] and "--spec" in sys.argv:
    entry = {{"time": time.time(), "status": result.returncode}}
    try:
        answer = json.loads(result.stdout)
        entry["codes"] = sorted({{d["code"] for d in answer["diagnostics"]}})
        entry.update(answer["digests"]) # not if the kernel has a wrong syntax
    except (ValueError, KeyError):
        pass
    with open(here / "checks.jsonl", "a") as file:
        file.write(json.dumps(entry) + "\\n")
sys.exit(result.returncode)
'''


def prepare(folder, name, options):
    """Writes the files of a task. It starts no program, see main."""
    (folder / 'bin').mkdir(parents=True)
    (folder / 'docs').mkdir()
    shutil.copy(options.cli, folder / 'bin/sconeml')
    for library in options.library.parent.glob('libsconeml.*'):
        if library.suffix != '.a':
            shutil.copy(library, folder / 'bin')
    shutil.copy(HERE / 'tasks' / f'{name}.json', folder / 'spec.json')
    for document in DOCUMENTS:
        shutil.copy(ROOT / 'docs' / f'{document}.md', folder / 'docs')
    (folder / 'TASK.md').write_text(TASK)
    (folder / 'sconeml').write_text(RECORDER.format(python=sys.executable))
    (folder / 'sconeml').chmod(0o755)


def inspect(folder, name, options):
    """Rather no run than one without the tool, or with the solutions."""
    subprocess.run([*hidden(options.hide), './sconeml', '--version'], cwd=folder, check=True,
                   capture_output=True)
    if sys.platform == 'darwin':
        solution = HERE / 'solutions' / f'{name}.kernel'
        if not subprocess.run([*hidden(options.hide), 'cat', str(solution)], capture_output=True).returncode:
            raise RuntimeError('the agent could read the solutions')


def hidden(paths):
    """A command before the agent, so that it cannot read the solutions. Only on macOS."""
    if sys.platform != 'darwin':
        return []
    rules = ' '.join(f'(subpath {json.dumps(str(p))})' for p in paths)
    return ['sandbox-exec', '-p', f'(version 1) (allow default) (deny file-read* file-write* {rules})']


def agent_environment():
    """Tests may put a cache before z3 (SolverCache.cpp), which is in the checkout that agents cannot read."""
    env = dict(os.environ)
    if Path(env.get('SCONEML_Z3', '')).name == 'solver_cache':
        del env['SCONEML_Z3']
        if program := env.pop('SCONEML_Z3_PROGRAM', None):
            env['SCONEML_Z3'] = program
    return env


def run_agent(folder, options):
    """Returns the seconds it took and whether it had to be stopped."""
    start = time.monotonic()
    with open(folder / 'TASK.md') as task, open(folder / 'agent.out', 'w') as out, \
            open(folder / 'agent.err', 'w') as err:
        agent = subprocess.Popen([*hidden(options.hide), '/bin/sh', '-c', options.agent], cwd=folder,
                                 stdin=task, stdout=out, stderr=err, start_new_session=True,
                                 env=agent_environment())
        try:
            agent.wait(options.minutes * 60)
            stopped = False
        except subprocess.TimeoutExpired:
            stopped = True
        # Also what it started and left behind.
        try:
            os.killpg(agent.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        agent.wait()
    return time.monotonic() - start, stopped


def specification(name):
    return hashlib.sha256((HERE / 'tasks' / f'{name}.json').read_bytes()).hexdigest()


def judge(kernel, name, cli, mutations=0, text=None):
    """The answer of the tool for a kernel in a file, or for `text` if the kernel is `-`."""
    spec = HERE / 'tasks' / f'{name}.json'
    # A busy machine needs more than the default time for a proof, and must not reject the kernel.
    result = subprocess.run(
        [cli, 'check', str(kernel), '--spec', str(spec), '--spec-digest', specification(name),
         '--timeout', '60000',
         *(['--mutations', str(mutations)] if mutations else [])],
        input=text, capture_output=True, text=True)
    if result.returncode not in (0, 3):
        raise RuntimeError(f'{name}: no answer from the check: {result.stderr}')
    return json.loads(result.stdout)


class Library:
    """Runs kernels through the C library, on the interpreter and on Metal."""

    class Error(ctypes.Structure):
        _fields_ = [('code', ctypes.c_int32), ('message', ctypes.c_char * 512)]

    def __init__(self, path):
        self.library = ctypes.CDLL(str(path))
        for name in ('sconeml_buffer_release', 'sconeml_kernel_release'):
            getattr(self.library, name).argtypes = [ctypes.c_void_p]
            getattr(self.library, name).restype = None

    def call(self, name, *arguments):
        error = self.Error()
        if getattr(self.library, name)(*arguments, ctypes.byref(error)):
            raise RuntimeError(error.message.decode())

    def run(self, text, metal, launches):
        """The contents of all output buffers after each launch, which has the contents of all
        buffers and the parameters by name, and the number of threads."""
        plain = re.sub(r';[^\n]*', '', text)
        group = [int(n) for n in re.search(r'\(group\s+(\d+)\s+(\d+)\s+(\d+)\s*\)', plain).groups()]
        buffers = re.findall(r'\((input|output)\s+([^\s()]+)\s', plain)
        parameters = re.findall(r'\(parameter\s+([^\s()]+)\s', plain)
        kernel = ctypes.c_void_p()
        self.call('sconeml_kernel_create', text.encode(), ctypes.c_uint32(metal), ctypes.c_int32(1),
                  ctypes.byref(kernel))
        try:
            for contents, values, threads in launches:
                handles = {}
                try:
                    for _, name in buffers:
                        data = contents[name]
                        handles[name] = ctypes.c_void_p()
                        self.call('sconeml_buffer_create_bytes', ctypes.c_size_t(len(data)),
                                  ctypes.byref(handles[name]))
                        self.call('sconeml_buffer_write_bytes', handles[name], ctypes.c_size_t(0), data,
                                  ctypes.c_size_t(len(data)))
                    self.call('sconeml_kernel_launch', kernel,
                              (ctypes.c_void_p * len(buffers))(*(handles[n].value for _, n in buffers)),
                              ctypes.c_size_t(len(buffers)),
                              (ctypes.c_uint32 * len(parameters))(*(values[n] for n in parameters)),
                              ctypes.c_size_t(len(parameters)),
                              (ctypes.c_uint32 * 3)(*(-(-t // g) for t, g in zip(threads, group))))
                    results = {}
                    for kind, name in buffers:
                        if kind == 'output':
                            data = ctypes.create_string_buffer(len(contents[name]))
                            self.call('sconeml_buffer_read_bytes', handles[name], ctypes.c_size_t(0), data,
                                      ctypes.c_size_t(len(data)))
                            results[name] = data.raw
                    yield results
                finally:
                    for handle in handles.values():
                        self.library.sconeml_buffer_release(handle)
        finally:
            self.library.sconeml_kernel_release(kernel)


def compare(text, name, library, metal, seed=1, number=12):
    """How many launches agree with the reference, and the first one that does not."""
    spec = json.loads((HERE / 'tasks' / f'{name}.json').read_text())
    output, = spec['outputs']
    dtype = spec['dtype']
    numbers = [int(n) for n in re.findall(r'\([iu]32\s+(\d+)\)', text)]
    junk = random.Random(seed)
    cases = []
    for sizes, inputs in reference.launches(spec, seed, number, numbers):
        contents = {n: reference.encode(v, dtype) for n, v in inputs.items()}
        expected = reference.RESULTS[name](sizes, *inputs.values())
        assert len(expected) == reference.count(output['shape'], sizes), name
        # A kernel must not rely on what is in its output.
        contents[output['name']] = junk.randbytes(len(expected) * (2 if dtype == 'f16' else 4))
        cases.append((sizes, expected, (
            contents, {n: reference.value(v, sizes) for n, v in spec['parameters'].items()},
            [reference.value(t, sizes) for t in spec['threads']])))
    for backend in (0, 1) if metal else (0,):
        where = 'Metal' if backend else 'the interpreter'
        results = library.run(text, backend, [launch for _, _, launch in cases])
        for sizes, expected, _ in cases:
            try:
                actual = next(results)[output['name']]
            except RuntimeError as error:
                return len(cases), f'{where}, {sizes}: {error}'
            # All NaNs are the same.
            actual = reference.encode(reference.decode(actual, dtype), dtype)
            if actual != reference.encode(expected, dtype):
                width = len(actual) // len(expected)
                wrong = next(i for i in range(len(expected)) if actual[i * width:(i + 1) * width] !=
                             reference.encode(expected[i:i + 1], dtype))
                return len(cases), f'{where}, {sizes}: element {wrong} is ' \
                    f'{reference.decode(actual, dtype)[wrong]} and not {expected[wrong]}'
    return len(cases), None


def attempt(name, options, library):
    folder = options.folder / name
    inspect(folder, name, options)
    seconds, stopped = run_agent(folder, options)
    result = {'task': name, 'accepted': False, 'wrong': None, 'checks': 0, 'trials': 0, 'kernels': 0,
              'seconds': round(seconds), 'stopped': stopped, 'codes': []}
    log = folder / 'checks.jsonl'
    if log.exists():
        checks = [json.loads(line) for line in log.read_text().splitlines()]
        # Agents also try kernels with specifications of their own.
        digest = specification(name)
        trials = [c for c in checks if c.get('specification', digest) != digest]
        result['checks'] = len(checks) - len(trials)
        result['trials'] = len(trials)
        result['kernels'] = len({c['kernel'] for c in checks if 'kernel' in c})
        result['codes'] = sorted({code for c in checks for code in c.get('codes', ())})
    answer = folder / 'answer.kernel'
    if not answer.is_file():
        result['codes'] = result['codes'] + ['no-answer']
        return result
    verdict = judge(answer, name, options.cli, options.mutations)
    result['accepted'] = verdict['accepted']
    result['open'] = sorted({d['code'] for d in verdict['diagnostics']})
    if verdict['accepted']:
        text = answer.read_text()
        result['lines'] = len([line for line in text.splitlines() if line.strip()])
        result['launches'], result['wrong'] = compare(text, name, library, options.metal, number=options.launches)
    return result


def main():
    names = sorted(p.stem for p in (HERE / 'tasks').glob('*.json'))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cli', type=Path, default=ROOT / 'build/sconeml')
    parser.add_argument('--library', type=Path,
                        default=ROOT / 'build' / ('libsconeml.dylib' if sys.platform == 'darwin' else 'libsconeml.so'))
    parser.add_argument('--agent', required=True, help='a command for the shell, which gets TASK.md as its input')
    parser.add_argument('--task', action='append', choices=names, help='only this one; may be repeated')
    parser.add_argument('--folder', type=Path, help='a new folder for the runs, which is kept')
    parser.add_argument('--output', type=Path, help='a file for the results as JSON')
    parser.add_argument('--parallel', type=int, default=2)
    parser.add_argument('--minutes', type=float, default=30, help='the limit for each task')
    parser.add_argument('--mutations', type=int, default=0)
    parser.add_argument('--launches', type=int, default=12)
    parser.add_argument('--metal', action='store_true', help='compare on the GPU too')
    parser.add_argument('--hide', type=Path, action='append', default=[],
                        help='another path that the agent cannot read')
    options = parser.parse_args()
    options.cli = options.cli.resolve()
    common = subprocess.run(['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'], cwd=ROOT,
                            capture_output=True, text=True)
    options.hide = [p.resolve() for p in [
        *options.hide, ROOT, *([Path(common.stdout.strip()).parent] if common.returncode == 0 else [])]]
    options.folder = options.folder or Path(tempfile.mkdtemp(prefix='sconeml-agents-'))
    options.folder = options.folder.resolve()
    if any(options.folder.is_relative_to(p) for p in options.hide):
        parser.error('the folder must be outside this checkout')
    options.library = options.library.resolve()
    library = Library(options.library)
    print(f'runs are in {options.folder}', flush=True)

    # One task must not end the others.
    def failure(name, error):
        return {'task': name, 'accepted': False, 'error': f'{type(error).__name__}: {error}'}

    def prepared(name):
        try:
            prepare(options.folder / name, name, options)
        except Exception as error:
            return failure(name, error)

    def one(name, result):
        try:
            result = result or attempt(name, options, library)
        except Exception as error:
            result = failure(name, error)
        print(json.dumps(result), flush=True)
        return result

    tasks = options.task or names
    # All files are written before the threads start programs. Linux does not start a program that is
    # open for writing, and what another thread starts meanwhile has it open for a moment too.
    failures = [prepared(name) for name in tasks]
    with ThreadPoolExecutor(options.parallel) as pool:
        results = list(pool.map(one, tasks, failures))
    accepted = [r for r in results if r['accepted']]
    wrong = [r for r in accepted if r.get('wrong')]
    errors = [r for r in results if 'error' in r]
    print(f'{len(accepted)} of {len(results)} accepted, {len(wrong)} of them wrong')
    if options.output:
        options.output.write_text(json.dumps(results, indent=1) + '\n')
    sys.exit(1 if wrong or errors else 0)


if __name__ == '__main__':
    main()
