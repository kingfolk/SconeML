#!/usr/bin/env python3
"""Builds the OCaml programs in the documents against the installed package and runs them.

A block that begins with `open Scone` or `module C = Scone.Compute` is a program. In a file with
the line `<!-- one program -->`, all blocks together are one, with an empty line between them.
A `text` block is the exact output of the OCaml block before it. An output that changes from run
to run stands in a block without a language and is not compared.

Without Metal, programs are built but not run, except for the blocks of a single program before
the line `<!-- from here on with Metal -->`.
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys

EXECUTABLE = '''(executable
 (name main)
 (libraries sconeml sconeml.safetensors)
 (preprocess (pps sconeml.ppx)))
'''
ONE_PROGRAM = '<!-- one program -->'
WITH_METAL = '<!-- from here on with Metal -->'
END = '\x01'

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--build', type=pathlib.Path, required=True, help='folder for the generated project')
parser.add_argument('--require-metal', action='store_true')
parser.add_argument('documents', nargs='+', type=pathlib.Path)
options = parser.parse_args()


class Block:
    def __init__(self, line, code):
        self.line, self.code, self.output, self.shown, self.metal = line, code, None, False, False


def programs(path):
    """The programs of a document: their blocks and Dune stanza."""
    text = path.read_text(encoding='utf-8')
    one_program = ONE_PROGRAM in text.split('\n')
    blocks, stanza, metal = [], EXECUTABLE, False
    for part in re.finditer(rf'^```(\w*)\n(.*?)^```$|^{WITH_METAL}$', text, re.M | re.S):
        if part[0] == WITH_METAL:
            metal = True
        elif part[1] == 'ocaml':
            blocks.append(Block(text.count('\n', 0, part.start()) + 2, part[2]))
            blocks[-1].metal = metal
        elif part[1] == 'text':
            if blocks and blocks[-1].output is None:
                blocks[-1].output = part[2]
            elif one_program:
                sys.exit(f'{path}: an output without a program')
        elif part[1] == 'lisp' and part[2].startswith('(executable\n'):
            stanza = part[2]
        elif part[1] == '' and blocks:
            blocks[-1].shown = True
    if one_program:
        return [(blocks, stanza)] if blocks else []
    whole = [b for b in blocks if re.match(r'open Scone\b|module C = Scone\.Compute\b', b.code)]
    for block in whole:
        block.metal = True
    return [([b], stanza) for b in whole]


def write(path, text):
    # Dune builds again only what has changed.
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding='utf-8') != text:
        path.write_text(text, encoding='utf-8')


found = {}
for document in options.documents:
    for number, (blocks, stanza) in enumerate(programs(document), 1):
        name = f'{document.stem.lower().replace("-", "_")}_{number}'
        # The mark takes the empty line between two blocks, so that positions are those of a reader.
        source, metal = '', False
        for block in blocks:
            if block.metal and not metal:
                source += 'let () = if not (Scone.metal_available ()) then exit 0;;'
                metal = True
            source += f'{block.code}let () = print_string "\\001"\n'
        found[name] = (document, blocks)
        write(options.build / name / 'main.ml', source)
        write(options.build / name / 'dune', stanza)
if not found:
    sys.exit('no programs were found')
write(options.build / 'dune-project', '(lang dune 3.15)\n')
write(options.build / 'dune', '(dirs ' + ' '.join(found) + ')\n')
if subprocess.run(['dune', 'build', '--root', str(options.build),
                   *(f'./{name}/main.exe' for name in found)]).returncode != 0:
    sys.exit('a program in the documents does not build: '
             + ', '.join(f'{name} is at {document}:{blocks[0].line}' for name, (document, blocks) in found.items()))

problems = []
complete = 0
for name, (document, blocks) in found.items():
    folder = options.build / name
    executable = (options.build / '_build/default' / name / 'main.exe').resolve()
    result = subprocess.run([str(executable)], cwd=folder, capture_output=True, text=True, timeout=300,
                            env={**os.environ, 'OCAMLRUNPARAM': 'b'})
    outputs = result.stdout.replace(f'{name}/main.ml', 'main.ml').split(END)
    if result.returncode != 0:
        block = blocks[min(len(outputs), len(blocks)) - 1]
        problems.append(f'{document}:{block.line}: failed with status {result.returncode}\n{result.stderr}')
        continue
    if len(outputs) == len(blocks) + 1:
        complete += 1
    elif options.require_metal or not blocks[len(outputs) - 1].metal:
        problems.append(f'{document}:{blocks[len(outputs) - 1].line}: the program ended early')
    for block, output in zip(blocks, outputs[:-1]):
        if output != (block.output or '') and not (block.shown and block.output is None and output):
            problems.append(f'{document}:{block.line}: the output is\n{output}and the document says\n{block.output or ""}')
if problems:
    sys.exit('\n'.join(problems))
print(f'Documentation: {len(found)} OCaml programs built, {complete} of them ran completely and as described')
