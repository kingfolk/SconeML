#!/usr/bin/env python3
"""Compares the interfaces of the OCaml libraries with those of earlier releases: every function
and type stays as it is, and only new ones are added. Also compares the programs of
programs_1_0.ml with their list in docs/compatibility.md.

`tools/version.py release` copies the interfaces to test/abi/released-*.mli, and those that were
there to previous-*.mli. What a release loses is missing in one of them."""
import argparse
import pathlib
import re
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cmi-dir', required=True, help='compiled interface of Scone')
p.add_argument('--ocamlc', default='ocamlc')
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[3]
# These get new cases and fields, see docs/compatibility.md. OCaml itself wants equal types.
GROWING = ['dtype', 'backend', 'kernel', 'element', 'verdict', 'verification', 'memory_statistics',
           'compilation_statistics', 'run_statistics', 'step', 'profile', 'work', 'stage']


def interfaces(scone, safetensors, json):
    """The interfaces of Scone and Safetensors, the second one with that of Json."""
    scone, files, json = [(root / name).read_text(encoding='utf-8') for name in (scone, safetensors, json)]
    assert files.count('module Json = Json') == 1
    return {'Scone': scone, 'Safetensors': files.replace('module Json = Json', f'module Json : sig\n{json}\nend')}


def definition(text, name):
    """The part of an interface that defines a growing type, and its cases or fields."""
    found = re.findall(rf'^( *)(type [^\n=]*\b{name} =.*?)(?=\n\s*\n|\n\1(?:type|val|exception|module|end|\(\*\*)|\n *end\b|\Z)', text, re.M | re.S)
    if len(found) != 1:
        raise SystemExit(f'{len(found)} types {name} in an interface')
    body = re.sub(r'\(\*.*?\*\)', ' ', found[0][1], flags=re.S).split('=', 1)[1].strip()
    parts = body[1:-1].split(';') if body.startswith('{') else body.split('|')
    return found[0][1], [' '.join(part.split()) for part in parts if part.strip()]


def grown(old, new):
    """The older interface, with the cases and fields that were added since."""
    for name in GROWING:
        if re.search(rf'^ *type [^\n=]*\b{name} =', old, re.M):
            (before, parts), (after, now) = definition(old, name), definition(new, name)
            rest = iter(now)
            for part in parts:
                if part not in rest:
                    raise ValueError(f'{name}: {part!r} was changed, moved or removed')
            old = old.replace(before, after)
    return old


def problem(old, new):
    """What prevents a program that was written for the old interface from using the new one."""
    try:
        old = grown(old, new)
    except ValueError as error:
        return str(error)
    # OCaml itself compares them. New cases can name types that the older interface does not have.
    with tempfile.TemporaryDirectory(prefix='sconeml-interface-') as folder:
        path = pathlib.Path(folder) / 'comparison.ml'
        path.write_text(f'''module type New = sig
# 1 "new.mli"
{new}
end
module Check (New : New) = struct
open New
module type Old = sig
# 1 "old.mli"
{old}
end
module _ : Old = New
end
''', encoding='utf-8')
        result = subprocess.run([a.ocamlc, '-w', '-a', '-I', a.cmi_dir, '-c', str(path)], text=True, capture_output=True)
    return (result.stderr or 'ocamlc failed') if result.returncode else None


present = interfaces('bindings/ocaml/lib/scone.mli', 'bindings/ocaml/files/safetensors.mli', 'bindings/ocaml/files/json.mli')
released, previous = [interfaces(*(f'test/abi/{which}-{name}.mli' for name in ('scone', 'safetensors', 'json')))
                      for which in ('released', 'previous')]
pairs = [('the release before to the latest one', previous, released), ('the latest release to this version', released, present)]
if (root / 'test/abi/1.0').exists():  # from the first candidate of 1.0 on
    pairs.append(('version 1.0 to this one', interfaces(*(f'test/abi/1.0/{name}.mli' for name in ('scone', 'safetensors', 'json'))), present))
for name, old, new in pairs:
    for library in old:
        found = problem(old[library], new[library])
        if found:
            raise SystemExit(f'{library} changed from {name}:\n{found}')

# The comparison finds each kind of change, and accepts what is only added.
scone = released['Scone']
for name, old, new, message in [
        ('removed', 'val metal_available :', 'val metal_name : unit -> string\nval metal_available :', 'metal_name'),
        ('argument', 'val dims :', 'val dims : ?all:bool ->', 'dims'),
        ('result', 'val abi_version : unit -> int', 'val abi_version : unit -> string', 'abi_version'),
        ('type', 'type axis = X | Y | Z', 'type axis = X | Y', 'axis'),
        ('case', 'type backend = CPU |', 'type backend = Other | CPU |', 'backend'),
        ('order', 'type backend = CPU | Metal |', 'type backend = Metal | CPU |', 'backend'),
        ('field', '    prepare_ms : float;', '    prepare_ms : float; other : int;', 'compilation_statistics'),
        ('field type', '    prepare_ms : float;', '    prepare_ms : int;', 'compilation_statistics'),
        ('module', 'module Tune : sig', 'module Tuning : sig end\nmodule Tune : sig', 'Tuning')]:
    assert scone.count(old) == 1, name
    found = problem(scone.replace(old, new), scone)
    if not found or message not in found:
        raise SystemExit(f'{name}: expected a problem with {message}, not {found}')
added = scone
for old, new in [('type half\n', 'type half\ntype i8\n'), ('| F16 : f16 dtype', '| I8 : i8 dtype | F16 : f16 dtype'),
                 ('    | U32 : (u32, int) element\n', '    | I8 : (i8, int) element  (** new; *)\n    | U32 : (u32, int) element\n'),
                 ('    prepare_ms : float;', '    other : int;\n    prepare_ms : float;'), ('races : verdict;', 'races : verdict; other : verdict;'),
                 ('val dims :', 'val other : i8 expr\nval dims :')]:
    assert added.count(old) == 1, old
    added = added.replace(old, new)
found = problem(scone, added)
if found:
    raise SystemExit(f'an interface with additions was rejected:\n{found}')

programs = re.findall(r'^let \(\) = program "([^"]+)"', (root / 'bindings/ocaml/test/programs_1_0.ml').read_text(encoding='utf-8'), re.M)
listed = re.findall(r'^\| `([^`]+)` \|', (root / 'docs/compatibility.md').read_text(encoding='utf-8'), re.M)
if programs != listed or len(set(programs)) != len(programs):
    raise SystemExit(f'docs/compatibility.md lists {listed}, but the programs are {programs}')
functions = len(re.findall(r'^ *val ', ''.join(released.values()), re.M))
print(f'OCaml interface: {functions} functions of the latest release, and {len(programs)} programs of 1.0')
