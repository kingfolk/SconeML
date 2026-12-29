#!/usr/bin/env python3
"""Checks tools/version.py on copies of the files that name the version."""
import pathlib
import shutil
import subprocess
import sys
import tempfile

root = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root / 'tools'))
from version import BASELINE, FROZEN, INTERFACES, PREVIOUS, Repository  # noqa: E402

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
    for file in [*files, *INTERFACES, *INTERFACES.values()]:
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / file, folder / file)
    for file, copy in BASELINE.items():  # which versions after 1.0.0 have
        (folder / copy).parent.mkdir(exist_ok=True)
        shutil.copy(root / file, folder / copy)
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

    for name in INTERFACES:
        with (folder / name).open('a', encoding='utf-8') as interface:
            interface.write('/* new */\n')
    assert run(folder, 'release', '--date', '2030-01-02') == number
    for name, copy in INTERFACES.items():
        assert (folder / copy).read_text(encoding='utf-8').endswith('/* new */\n')
        assert (folder / PREVIOUS[copy]).read_bytes() == (root / copy).read_bytes()
        (folder / copy).write_text('', encoding='utf-8')
        run(folder, 'check', message=copy)
        shutil.copy(folder / name, folder / copy)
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
    guide = (folder / 'docs/install.md').read_text(encoding='utf-8')
    install = notes[notes.index('opam pin'):notes.index('```\n\nThis also')]
    assert install in guide and install.endswith('\nopam install sconeml\n'), 'the guide and the notes install alike'
    assert 'opam pin' not in run(folder, 'notes', '0.3.0')

    run(folder, 'develop', number, message='must be X.Y.Z after')
    run(folder, 'develop', '3000.0', message='must be X.Y.Z after')
    assert run(folder, 'develop', '3000.10.0') == '3000.10.0-dev'
    developed = state(folder)
    assert '(version 3000.10.0~dev)' in developed['bindings/ocaml/dune-project']
    assert developed['docs/install.md'] == released['docs/install.md']
    assert f'The latest release is\n[{number}](' in developed['Readme.md']

    # Two candidates of a version, and then the version. The guides keep the latest release.
    def describe(text):
        changes.write_text(changes.read_text(encoding='utf-8').replace('Nothing yet.', text, 1), encoding='utf-8')
    for candidate in ('3000.10.0-rc.1', '3000.10.0-rc.2'):
        describe(f'- Text of {candidate}.')
        assert run(folder, 'release', '--candidate', '--date', '2030-01-03') == candidate
        ready = state(folder)
        assert f'## {candidate} (2030-01-03)' in ready['CHANGELOG.md']
        assert f'(version {candidate.replace("-", "~")})' in ready['bindings/ocaml/dune-project']
        assert f'Release candidate: `{candidate}`. The latest release is\n[{number}](' in ready['Readme.md']
        assert ready['docs/install.md'] == released['docs/install.md']
        run(folder, 'check', '--tag', 'v' + candidate)
        run(folder, 'check', '--tag', 'v3000.10.0', message='does not belong')
        run(folder, 'release', message='no version in development')
        notes = run(folder, 'notes', candidate)
        assert notes.startswith(f'- Text of {candidate}.')
        assert f'/releases/download/v{candidate}/sconeml-{candidate}-macos-arm64.tar.xz\n' in notes
        run(folder, 'develop', '3000.9.0', message='must be X.Y.Z after')
        assert run(folder, 'develop', '3000.10.0') == '3000.10.0-dev'
        assert f'The latest release is\n[{number}](' in state(folder)['Readme.md']
    describe('- Text of the release.')
    assert run(folder, 'release', '--date', '2030-01-04') == '3000.10.0'
    assert state(folder)['docs/install.md'].count('sconeml-3000.10.0-macos-arm64') == 4
    assert run(folder, 'notes', '3000.10.0').startswith('- Text of the release.\n\n### Install')
    for file, text in developed.items():
        (folder / file).write_text(text, encoding='utf-8')

    # Every place that falls behind is found.
    for file in files:
        text = developed[file]
        old = '3000.10.0' if file != 'docs/install.md' else number
        assert old in text
        (folder / file).write_text(text.replace(old, '3000.9.0', 1), encoding='utf-8')
        run(folder, 'check', message=file if file != 'src/tensor/TensorProgramAPI.h' else 'the version is 3000.9.0')
        (folder / file).write_text(text, encoding='utf-8')
    run(folder, 'check')

# The interfaces of 1.0.0 and its candidates become a baseline, which later versions leave as it is.
with tempfile.TemporaryDirectory(prefix='sconeml-version-') as name:
    folder = pathlib.Path(name)
    for file in [*files, *INTERFACES, *INTERFACES.values(), *FROZEN]:
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        if file not in BASELINE.values():
            shutil.copy(root / file, folder / file)
    changes = folder / 'CHANGELOG.md'
    changes.write_text('# Changelog\n\n## 0.99.0 (in development)\n\n- New.\n\n## 0.98.0 (2030-01-01)\n\n- Old.\n', encoding='utf-8')
    Repository(folder).change('0.99.0-dev')

    def git(*words):
        subprocess.run(['git', '-C', str(folder), '-c', 'user.name=test', '-c', 'user.email=test@example.com', '-c', 'commit.gpgsign=false',
                        '-c', 'tag.gpgsign=false', '-c', 'core.autocrlf=false', '-c', 'core.hooksPath=/dev/null', *words], check=True, capture_output=True)

    def texts(names):
        return [(folder / name).read_text(encoding='utf-8') for name in names]

    def release(number, *words):
        """A new version with a comment of its own at the end of each interface."""
        changes.write_text(changes.read_text(encoding='utf-8').replace('Nothing yet.', '- New.', 1), encoding='utf-8')
        for file in INTERFACES:
            with (folder / file).open('a', encoding='utf-8') as interface:
                interface.write(f'/* {number} */\n')
        latest = texts(INTERFACES.values())
        assert run(folder, 'release', *words) == number
        assert texts(PREVIOUS.values()) == latest and texts(INTERFACES.values()) == texts(INTERFACES)
        return texts(INTERFACES)

    release('0.99.0')
    assert not (folder / 'test/abi/1.0/sconeml.h').exists()
    for number, words in [('1.0.0-rc.1', ['--candidate']), ('1.0.0-rc.2', ['--candidate']), ('1.0.0', [])]:
        run(folder, 'develop', '1.0.0')
        assert run(folder, 'frozen').startswith('nothing')
        stable = release(number, *words)
        assert texts(BASELINE.values()) == stable
        for file in BASELINE.values():
            text = (folder / file).read_text(encoding='utf-8')
            (folder / file).write_text('', encoding='utf-8')
            run(folder, 'check', message=f'{file}: differs')
            (folder / file).write_text(text, encoding='utf-8')
    git('init', '-q')
    git('add', '.')
    git('commit', '-q', '-m', 'release')
    run(folder, 'develop', '1.1.0')
    run(folder, 'frozen', message='of v1.0.0')
    git('tag', 'v1.0.0')
    for number in ('1.1.0', '2.0.0'):
        assert release(number) != stable and texts(BASELINE.values()) == stable
        assert run(folder, 'frozen') == f'{len(FROZEN)} files of version 1.0.0'
        for file in FROZEN:
            text = (folder / file).read_text(encoding='utf-8')
            (folder / file).write_text(text + '\n', encoding='utf-8')
            run(folder, 'frozen', message=f'{file}: differs from version 1.0.0')
            if file in BASELINE.values():
                (folder / file).unlink()
                run(folder, 'check', message=f'{file}: missing')
            (folder / file).write_text(text, encoding='utf-8')
        if number == '1.1.0':
            run(folder, 'develop', '2.0.0')
print('Version: files, release, candidates, next version, baseline of 1.0, notes and rejections passed')
