#!/usr/bin/env python3
"""Keep the version number in one state across the repository.

The version is "X.Y.Z-dev" during development, "X.Y.Z" in the commit of a release, and
"X.Y.Z-rc.N" in that of a release candidate.
"""
import argparse
import datetime
import pathlib
import re
import subprocess
import sys

REPOSITORY = 'https://github.com/kingfolk/SconeML'
FIRST_PACKAGE = (0, 4, 0)
NUMBER = r'(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)'
CANDIDATE = r'-rc\.[1-9]\d*'
HEADING = re.compile(rf'^## ({NUMBER}(?:{CANDIDATE})?) \((in development|\d{{4}}-\d\d-\d\d)\)$', re.M)
UNWRITTEN = 'Nothing yet.'
# Later versions keep what these declare, see docs/compatibility.md. A release copies them, and the copy of
# the release before stays as `previous`: the tests compare all three, so that a release can not hide a loss.
INTERFACES = {'include/sconeml.h': 'test/abi/released.h',
              'bindings/ocaml/lib/scone.mli': 'test/abi/released-scone.mli',
              'bindings/ocaml/files/safetensors.mli': 'test/abi/released-safetensors.mli',
              'bindings/ocaml/files/json.mli': 'test/abi/released-json.mli'}
PREVIOUS = {copy: copy.replace('released', 'previous') for copy in INTERFACES.values()}
# Version 1.0.0 and its candidates also write these copies. They never change after 1.0.0.
STABLE = (1, 0, 0)
BASELINE = {name: f'test/abi/1.0/{pathlib.PurePath(name).name}' for name in INTERFACES}
FROZEN = [*BASELINE.values(), 'test/abi/answers-1.0.json', 'bindings/ocaml/test/programs_1_0.ml']


class Problem(Exception):
    pass


def parts(version):
    """What versions are ordered by. A release comes after its candidates."""
    number, _, candidate = version.partition('-rc.')
    return *(int(n) for n in number.split('.')), int(candidate) if candidate else float('inf')


class Repository:
    def __init__(self, root):
        self.root = pathlib.Path(root)

    def read(self, name):
        return (self.root / name).read_text(encoding='utf-8')

    def write(self, name, text):
        (self.root / name).write_text(text, encoding='utf-8')

    def sections(self):
        """The versions of the changelog, latest first: number, date and text."""
        text = self.read('CHANGELOG.md')
        found = list(HEADING.finditer(text))
        if len(found) != len(re.findall(r'^## ', text, re.M)) or not found:
            raise Problem('CHANGELOG.md: headings are "## X.Y.Z (YYYY-MM-DD)" or "(in development)", '
                          'or have X.Y.Z-rc.N')
        ends = [m.start() for m in found[1:]] + [len(text)]
        return [(m[1], m[2], text[m.end():end].strip()) for m, end in zip(found, ends)]

    def latest(self):
        """The latest release that is no candidate. The guides name its package."""
        for number, date, _ in self.sections():
            if date != 'in development' and '-rc.' not in number:
                return number
        raise Problem('CHANGELOG.md: no version was released')

    def version(self):
        found = re.findall(r'TensorProgramVersion\[\] = "(.*)";',
                           self.read('src/tensor/TensorProgramAPI.h'))
        if len(found) != 1 or not re.fullmatch(f'{NUMBER}(-dev|{CANDIDATE})?', found[0]):
            raise Problem('src/tensor/TensorProgramAPI.h: expected one version X.Y.Z, X.Y.Z-dev or X.Y.Z-rc.N')
        return found[0]

    def places(self, version, released):
        """Each file that names a version: a pattern, its text, and how often it occurs."""
        if '-' not in version:
            state = f'Version: `{version}`; see the [changelog](CHANGELOG.md).'
        else:
            kind = 'Development version' if version.endswith('-dev') else 'Release candidate'
            state = (f'{kind}: `{version}`. The latest release is\n'
                     f'[{released}]({REPOSITORY}/releases/tag/v{released}); see the\n'
                     '[changelog](CHANGELOG.md).')
        return [
            ('src/tensor/TensorProgramAPI.h', r'TensorProgramVersion\[\] = ".*";',
             f'TensorProgramVersion[] = "{version}";', 1),
            # opam sorts 0.4.0~dev before 0.4.0.
            ('bindings/ocaml/dune-project', r'^\(version .*\)$',
             f'(version {version.replace("-", "~")})', 1),
            ('test/runner/CLIChecks.py', r"\['SconeML','.*?'\]", f"['SconeML','{version}']", 1),
            ('Readme.md', r'^(?:Version|Development version|Release candidate): (?:.+\n)+?.*\(CHANGELOG\.md\)\.$'
             r'|^Version: .*\(CHANGELOG\.md\)\.$', state, 1),
            ('docs/install.md', rf'/v{NUMBER}/', f'/v{released}/', 2),
            ('docs/install.md', rf'sconeml-{NUMBER}-macos', f'sconeml-{released}-macos', 4),
        ]

    def check(self):
        version, sections = self.version(), self.sections()
        number = version.removesuffix('-dev')
        latest, date, text = sections[0]
        if latest != number or (date == 'in development') != (version != number):
            raise Problem(f'CHANGELOG.md: starts with {latest} ({date}), but the version is {version}')
        numbers = [parts(s[0]) for s in sections]
        if numbers != sorted(set(numbers), reverse=True):
            raise Problem('CHANGELOG.md: versions are not in descending order')
        if any(s[1] == 'in development' for s in sections[1:]):
            raise Problem('CHANGELOG.md: only the first version can be in development')
        if version == number and text in ('', UNWRITTEN):
            raise Problem(f'CHANGELOG.md: {number} says nothing')
        for name, copy in INTERFACES.items():
            if version == number and self.read(name) != self.read(copy):
                raise Problem(f'{copy}: differs from {name} of the release')
        for name, copy in BASELINE.items():
            if version == number and parts(number)[:3] == STABLE and self.read(name) != self.read(copy):
                raise Problem(f'{copy}: differs from {name} of the release')
            if parts(number)[:3] > STABLE and not (self.root / copy).is_file():
                raise Problem(f'{copy}: missing')
        for name, pattern, expected, count in self.places(version, self.latest()):
            found = re.findall(pattern, self.read(name), re.M)
            if found != [expected] * count:
                raise Problem(f'{name}: expected {count} times {expected!r}, found {found}')
        return version

    def change(self, version):
        for name, pattern, text, _ in self.places(version, self.latest()):
            self.write(name, re.sub(pattern, lambda _: text, self.read(name), flags=re.M))

    def release(self, date, candidate=False):
        version = self.check()
        number = version.removesuffix('-dev')
        if version == number:
            raise Problem(f'{number} is no version in development')
        if self.sections()[0][2] in ('', UNWRITTEN):
            raise Problem(f'CHANGELOG.md: {number} says nothing')
        text, new = self.read('CHANGELOG.md'), number
        if candidate:
            new += f'-rc.{1 + sum(s[0].startswith(number + "-rc.") for s in self.sections())}'
        self.write('CHANGELOG.md', text.replace(
            f'## {number} (in development)', f'## {new} ({date.isoformat()})', 1))
        self.change(new)
        for name, copy in INTERFACES.items():
            self.write(PREVIOUS[copy], self.read(copy))
            self.write(copy, self.read(name))
        if parts(new)[:3] == STABLE:
            for name, copy in BASELINE.items():
                (self.root / copy).parent.mkdir(exist_ok=True)
                self.write(copy, self.read(name))
        return self.check()

    def frozen(self):
        """Compares the files that never change after version 1.0.0 with those of its tag."""
        if parts(self.check().removesuffix('-dev'))[:3] <= STABLE:
            return 'nothing is fixed before the release of 1.0.0'
        for name in FROZEN:
            old = subprocess.run(['git', '-C', str(self.root), 'show', f'v1.0.0:./{name}'], capture_output=True)
            if old.returncode:
                raise Problem(f'{name} of v1.0.0: {old.stderr.decode().strip()}')
            if old.stdout != (self.root / name).read_bytes():
                raise Problem(f'{name}: differs from version 1.0.0')
        return f'{len(FROZEN)} files of version 1.0.0'

    def develop(self, number):
        version = self.check()
        if version.endswith('-dev'):
            raise Problem(f'{version} is not released')
        if not re.fullmatch(NUMBER, number) or parts(number) <= parts(version):
            raise Problem(f'the next version must be X.Y.Z after {version}')
        text = self.read('CHANGELOG.md')
        self.write('CHANGELOG.md', text.replace(
            f'## {version} (', f'## {number} (in development)\n\n{UNWRITTEN}\n\n## {version} (', 1))
        self.change(number + '-dev')
        return self.check()

    def notes(self, number):
        """The text of a release. Links of the changelog lead to the files of its tag."""
        found = [s for s in self.sections() if s[0] == number and s[1] != 'in development']
        if not found:
            raise Problem(f'CHANGELOG.md: {number} was not released')
        files = f'{REPOSITORY}/blob/v{number}/'
        text = re.sub(r'\]\((?![a-z]+:|#)', f']({files}', found[0][2])
        if parts(number) < FIRST_PACKAGE:
            return text
        archive = f'{REPOSITORY}/releases/download/v{number}/sconeml-{number}-macos-arm64.tar.xz'
        return f'''{text}

### Install

On a Mac with Apple silicon and macOS 15 or later, for OCaml:

```sh
opam pin add --no-action {archive}
opam install sconeml
```

This also replaces an older version.

For C and the command line, unpack the same archive. See the [install guide]({files}docs/install.md).
The files are not signed by Apple; the guide says what to do if macOS refuses to load them.'''


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=pathlib.Path(__file__).resolve().parent.parent)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check', help='compare all places that name the version')
    check.add_argument('--tag', help='also require this tag of a release, such as v0.4.0')
    release = commands.add_parser('release', help='turn the version in development into a release')
    release.add_argument('--date', type=datetime.date.fromisoformat, default=datetime.date.today())
    release.add_argument('--candidate', action='store_true', help='make the next release candidate X.Y.Z-rc.N')
    develop = commands.add_parser('develop', help='begin the next version')
    develop.add_argument('number')
    notes = commands.add_parser('notes', help='print the text of a release')
    notes.add_argument('number')
    commands.add_parser('frozen', help='compare the files that version 1.0.0 fixed with its tag')
    a = parser.parse_args()
    repository = Repository(a.root)
    try:
        if a.command == 'check':
            version = repository.check()
            if a.tag is not None and a.tag != 'v' + version:
                raise Problem(f'the tag {a.tag} does not belong to version {version}')
            print(version)
        elif a.command == 'release':
            print(repository.release(a.date, a.candidate))
        elif a.command == 'develop':
            print(repository.develop(a.number))
        elif a.command == 'frozen':
            print(repository.frozen())
        else:
            print(repository.notes(a.number))
    except Problem as problem:
        sys.exit(f'version: {problem}')


if __name__ == '__main__':
    main()
