#!/usr/bin/env python3
"""Checks the links between the documents: files, headings and the index of the guides."""
import argparse
import pathlib
import re
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent.parent)
root = parser.parse_args().root.resolve()

documents = sorted([*root.glob('*.md'), *(root / 'docs').rglob('*.md')])
problems = []


def prose(path):
    """The lines outside of code blocks, with their numbers."""
    fence = None
    for number, line in enumerate(path.read_text(encoding='utf-8').split('\n'), 1):
        mark = re.match(r' {0,3}(```+)', line)
        if mark and fence is None:
            fence = mark[1]
        elif mark and line.strip() == fence:
            fence = None
        elif fence is None:
            yield number, line
    if fence is not None:
        problems.append(f'{path.relative_to(root)}: a code block does not end')


def anchors(path):
    """The names that GitHub gives to the headings."""
    found = set()
    for _, line in prose(path):
        if heading := re.match(r'#{1,6} +(.*?)(?: +#+)?$', line):
            text = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', heading[1])
            text = re.sub(r'[*`]', '', text).strip().lower()
            name = base = re.sub(r'[^\w\- ]', '', text).replace(' ', '-')
            count = 0
            while name in found:
                count += 1
                name = f'{base}-{count}'
            found.add(name)
    return found


headings = {path: anchors(path) for path in documents}
links = {path: set() for path in documents}
count = 0
for path in documents:
    numbers, lines = zip(*prose(path))
    text = '\n'.join(lines)
    for link in re.finditer(r'\]\(\s*<?([^)\s>]+)>?\s*\)', text):
        target = link[1]
        if re.match(r'[a-z][a-z0-9+.-]*:', target):
            continue
        count += 1
        place = f'{path.relative_to(root)}:{numbers[text.count(chr(10), 0, link.start())]}'
        name, _, anchor = target.partition('#')
        file = (path.parent / name).resolve() if name else path
        if not file.exists():
            problems.append(f'{place}: {name} does not exist')
            continue
        if not file.is_relative_to(root):
            problems.append(f'{place}: {name} is outside of the repository')
        links[path].add(file)
        if anchor and file in headings and anchor not in headings[file]:
            problems.append(f'{place}: {name or path.name} has no heading #{anchor}')

# Readers find every guide in the index, and every record in that of the history.
for folder in [root / 'docs', root / 'docs/history']:
    index = folder / 'README.md'
    for file in sorted(folder.glob('*.md')):
        if file != index and file not in links.get(index, ()):
            problems.append(f'{index.relative_to(root)}: does not name {file.name}')
if problems:
    sys.exit('\n'.join(problems))
if not count:
    sys.exit('no links were found')
print(f'Documentation: {count} links in {len(documents)} files passed')
