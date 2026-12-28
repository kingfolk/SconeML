#!/usr/bin/env python3
"""Compares the C header with those of earlier releases. ABI 1 only grows: every declaration
and constant of a release stays, and the library has all functions.

`tools/version.py release` copies the header to test/abi/released.h, and the header that was there
to previous.h. A declaration that a release loses is missing in one of them."""
import argparse
import pathlib
import re
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent.parent.parent
# Limits and counts can grow. A program passes the ones that it was compiled with.
GROWING = re.compile(r'SCONEML_\w+_(?:COUNT|CAPACITY)')


def declarations(text):
    """The declarations of a header and its constants, without comments and line breaks."""
    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
    text = re.sub(r'\\\n', ' ', text)
    constants = {name: value.strip() for name, value in re.findall(r'^#define[ \t]+(\w+)[ \t]+(.+)$', text, re.M)}
    text = re.sub(r'^#.*$', '', text, flags=re.M).replace('extern "C" {', '')
    found, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c == '{') - (c == '}')
        if c == ';' and depth == 0:
            found.append(' '.join(text[start:i].split()))
            start = i + 1
    return found, constants


def number(value):
    return int(value.rstrip('uUlL'), 0)


def changes(old, new):
    """What a program that was compiled with the old header could miss."""
    (before, constants), (after, now) = declarations(old), declarations(new)
    result = [f'changed or removed: {d}' for d in before if d not in after]
    for name, value in constants.items():
        if name not in now:
            result.append(f'removed: {name}')
        elif now[name] != value and not (GROWING.fullmatch(name) and re.fullmatch(r'\d+[uUlL]*', value)
                                         and re.fullmatch(r'\d+[uUlL]*', now[name]) and number(now[name]) >= number(value)):
            result.append(f'changed: {name} is {now[name]}, not {value}')
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--library', required=True)
a = parser.parse_args()
header, released, previous, first = [(root / name).read_text(encoding='utf-8') for name in (
    'include/sconeml.h', 'test/abi/released.h', 'test/abi/previous.h', 'test/abi/0.3.0/sconeml.h')]
pairs = [('version 0.3.0 to this one', first, header), ('the release before to the latest one', previous, released),
         ('the latest release to this version', released, header)]
stable = root / 'test/abi/1.0/sconeml.h'  # from the first candidate of 1.0 on
if stable.exists():
    pairs.append(('version 1.0 to this one', stable.read_text(encoding='utf-8'), header))
for name, old, new in pairs:
    found = changes(old, new)
    if found:
        sys.exit(f'ABI 1 changed from {name}:\n' + '\n'.join(found))

# The library exports what the header declares.
functions = [name for d in declarations(header)[0] if not d.startswith('typedef')
             for name in re.findall(r'\b(sconeml_\w+)\s*\(', d)[:1]]
# Reads the names instead of loading the library, which a build with sanitizers does not allow.
listed = subprocess.run(['nm', *(['-gU'] if sys.platform == 'darwin' else ['-D', '--defined-only']), a.library],
                        capture_output=True, text=True, check=True).stdout
exported = {line.split()[-1].removeprefix('_') for line in listed.splitlines() if line.split()}
missing = [name for name in functions if name not in exported]
if missing or len(functions) < 80:
    sys.exit(f'of {len(functions)} functions the library lacks {missing}')

# The comparison finds each kind of change.
sample = '''#define A_LIMIT 4u
#define SCONEML_X_COUNT 2u
/* a; comment */
extern "C" {
typedef struct { int32_t a; int32_t b; } pair;
int f(const pair *, int32_t x)
    NOTHROW;
}
'''
assert declarations(sample) == (['typedef struct { int32_t a; int32_t b; } pair', 'int f(const pair *, int32_t x) NOTHROW'],
                                {'A_LIMIT': '4u', 'SCONEML_X_COUNT': '2u'})
for old, new, problems in [
        ('int f(', 'int g(int);\nint f(', 0), ('_COUNT 2u', '_COUNT 3u', 0), ('/* a; comment */', '', 0),
        ('_COUNT 2u', '_COUNT 1u', 1), ('LIMIT 4u', 'LIMIT 5u', 1), ('#define A_LIMIT 4u\n', '', 1),
        ('int32_t x', 'int64_t x', 1), ('int32_t b;', 'int32_t b; int32_t c;', 1),
        ('int32_t a; int32_t b;', 'int32_t b; int32_t a;', 1), ('int f(', 'int g(', 1)]:
    assert old in sample
    found = changes(sample, sample.replace(old, new))
    assert len(found) == problems, (old, new, found)
print(f'C ABI 1: {len(functions)} functions, and all declarations since version 0.3.0')
