#!/usr/bin/env python3
"""Checks tools/version.py on copies of the files that name the version."""
import pathlib
import shutil
import subprocess
import sys
import tempfile

root = pathlib.Path(__file__).resolve().parent.parent.parent
files = ['CHANGELOG.md', 'Readme.md', 'bindings/ocaml/dune-project', 'docs/install.md',
         'src/tensor/TensorProgramAPI.h', 'test/runner/CLIChecks.py']


def run(folder, *words, message=None):
    result = subprocess.run([sys.executable, str(root / 'tools/version.py'), '--root', str(folder), *words],
                            capture_output=True, text=True)
    if (result.returncode == 0) != (message is None) or message is not None and message not in result.stderr:
        raise SystemExit(f'version.py {" ".join(words)}: expected {message or "success"}\n'
                         + result.stdout + result.stderr)
    return result.stdout.strip()


def state(folder):
    return {name: (folder / name).read_text(encoding='utf-8') for name in files}


# The checkout itself is consistent.
version = run(root, 'check')
run(root, 'check', '--tag', 'v9.9.9', message='does not belong to version ' + version)

with tempfile.TemporaryDirectory(prefix='sconeml-version-') as name:
    folder = pathlib.Path(name)
    for file in [*files, 'include/sconeml.h', 'test/abi/released.h']:
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / file, folder / file)
    # Start from a known state, whichever the checkout has.
    if not version.endswith('-dev'):
        run(folder, 'develop', '1000.0.0')
    number = run(folder, 'check').removesuffix('-dev')
    run(folder, 'develop', '2000.0.0', message='is not released')
    run(folder, 'notes', number, message='was not released')
    changes = folder / 'CHANGELOG.md'
    lines = changes.read_text(encoding='utf-8').split('\n## ')
    lines[1] = f'{number} (in development)\n\nNothing yet.\n'
    changes.write_text('\n## '.join(lines), encoding='utf-8')
    before = state(folder)
    run(folder, 'release', '--date', '2030-01-02', message='says nothing')
    assert state(folder) == before
    changes.write_text(before['CHANGELOG.md'].replace(
        'Nothing yet.', '- [New](docs/new.md#part), [web](https://example.com), [here](#x).'), encoding='utf-8')

    header, kept = folder / 'include/sconeml.h', folder / 'test/abi/released.h'
    header.write_text(header.read_text(encoding='utf-8') + '/* new */\n', encoding='utf-8')
    assert run(folder, 'release', '--date', '2030-01-02') == number
    assert kept.read_text(encoding='utf-8').endswith('/* new */\n')
    kept.write_text('', encoding='utf-8')
    run(folder, 'check', message='test/abi/released.h')
    shutil.copy(header, kept)
    released = state(folder)
    assert f'## {number} (2030-01-02)' in released['CHANGELOG.md']
    assert f'(version {number})' in released['bindings/ocaml/dune-project']
    assert f'Version: `{number}`; see' in released['Readme.md']
    assert released['docs/install.md'].count(f'sconeml-{number}-macos-arm64') == 4
    run(folder, 'check', '--tag', 'v' + number)
    run(folder, 'check', '--tag', number, message='does not belong')
    run(folder, 'release', message='no version in development')
    notes = run(folder, 'notes', number)
    files_of_tag = f'https://github.com/kingfolk/SconeML/blob/v{number}/'
    assert f'- [New]({files_of_tag}docs/new.md#part), [web](https://example.com), [here](#x).\n' in notes
    assert f'/releases/download/v{number}/sconeml-{number}-macos-arm64.tar.xz\n' in notes and '\n## ' not in notes
    assert 'opam pin' not in run(folder, 'notes', '0.3.0')

    run(folder, 'develop', number, message='must be X.Y.Z after')
    run(folder, 'develop', '3000.0', message='must be X.Y.Z after')
    assert run(folder, 'develop', '3000.10.0') == '3000.10.0-dev'
    developed = state(folder)
    assert '(version 3000.10.0~dev)' in developed['bindings/ocaml/dune-project']
    assert developed['docs/install.md'] == released['docs/install.md']
    assert f'The latest release is\n[{number}](' in developed['Readme.md']

    # Every place that falls behind is found.
    for file in files:
        text = developed[file]
        old = '3000.10.0' if file != 'docs/install.md' else number
        assert old in text
        (folder / file).write_text(text.replace(old, '3000.9.0', 1), encoding='utf-8')
        run(folder, 'check', message=file if file != 'src/tensor/TensorProgramAPI.h' else 'the version is 3000.9.0')
        (folder / file).write_text(text, encoding='utf-8')
    run(folder, 'check')
print('Version: files, release, next version, notes and rejections passed')
