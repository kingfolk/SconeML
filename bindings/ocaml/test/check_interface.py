#!/usr/bin/env python3
"""Compares the interfaces of the OCaml libraries with those of the latest release: every function
and type stays as it is, and only new ones are added. Also compares the programs of
programs_1_0.ml with their list in docs/compatibility.md.

`tools/version.py release` copies the interfaces to test/abi/released-*.mli. docs/compatibility.md
says which types may get new cases and fields. Then the copy has to be changed by hand."""
import argparse
import pathlib
import re
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cmi-dir', required=True, help='compiled interface of Scone')
p.add_argument('--files-cmi-dir', required=True, help='and of Safetensors')
p.add_argument('--ocamlc', default='ocamlc')
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[3]
released, files, json = [(root / f'test/abi/released-{name}.mli').read_text(encoding='utf-8')
                         for name in ('scone', 'safetensors', 'json')]


def accepts(folder, name, interface, library='Scone'):
    """OCaml itself says whether the library can be used as one with the older interface."""
    path = pathlib.Path(folder) / (name + '.ml')
    path.write_text(f'module type Released = sig\n# 1 "released.mli"\n{interface}\nend\nmodule _ : Released = {library}\n',
                    encoding='utf-8')
    return subprocess.run([a.ocamlc, '-w', '-a', '-I', a.cmi_dir, '-I', a.files_cmi_dir, '-c', str(path)], text=True, capture_output=True)


with tempfile.TemporaryDirectory(prefix='sconeml-interface-') as folder:
    files = files.replace('module Json = Json', f'module Json : sig\n{json}\nend')
    for name, interface in [('Scone', released), ('Safetensors', files)]:
        result = accepts(folder, name.lower() + '_interface', interface, name)
        if result.returncode:
            raise SystemExit(f'{name} differs from the latest release:\n' + result.stderr)
    # The comparison finds each kind of change. Here the older interface is the changed one.
    for name, old, new, message in [
            ('removed', 'val metal_available :', 'val metal_name : unit -> string\nval metal_available :', 'metal_name'),
            ('argument', 'val dims :', 'val dims : ?all:bool ->', 'dims'),
            ('result', 'val abi_version : unit -> int', 'val abi_version : unit -> string', 'abi_version'),
            ('case', 'type backend = CPU |', 'type backend = Other | CPU |', 'backend'),
            ('field', '    prepare_ms : float;', '    prepare_ms : float; other : int;', 'compilation_statistics'),
            ('module', 'module Tune : sig', 'module Tuning : sig end\nmodule Tune : sig', 'Tuning')]:
        if released.count(old) != 1:
            raise SystemExit(f'{name}: {old!r} is not once in the interface')
        result = accepts(folder, name, released.replace(old, new))
        if not result.returncode or message not in result.stderr:
            raise SystemExit(f'{name}: expected an error about {message}\n{result.stderr}')

programs = re.findall(r'^let \(\) = program "([^"]+)"', (root / 'bindings/ocaml/test/programs_1_0.ml').read_text(encoding='utf-8'), re.M)
listed = re.findall(r'^\| `([^`]+)` \|', (root / 'docs/compatibility.md').read_text(encoding='utf-8'), re.M)
if programs != listed or len(set(programs)) != len(programs):
    raise SystemExit(f'docs/compatibility.md lists {listed}, but the programs are {programs}')
functions = len(re.findall(r'^ *val ', released + files, re.M))
print(f'OCaml interface: {functions} functions of the latest release, and {len(programs)} programs of 1.0')
