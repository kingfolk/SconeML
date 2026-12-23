#!/usr/bin/env python3
"""Compile invalid kernels and verify PPX/type diagnostics retain source locations."""
import argparse
import pathlib
import shlex
import subprocess
import tempfile
p = argparse.ArgumentParser()
p.add_argument('--driver', required=True)
p.add_argument('--cmi-dir', required=True)
p.add_argument('--ocamlc', default='ocamlc')
a = p.parse_args()
cases = {
    'capture': ('fun x -> x + host', 'free value host'),
    'host_call': ('fun x -> sin x', 'unsupported call'),
    'conditional': ('fun x -> if true then x else x', 'unsupported expression'),
    'recursive': ('fun x -> let rec y = x in y', 'unsupported expression'),
    'tuple_binding': ('fun x -> let (a,b) = x in a', 'one variable pattern'),
    'duplicate_input': ('fun x x -> x', 'duplicate kernel input'),
    'labelled_input': ('fun ~x -> x', 'unlabelled variable parameters'),
    'wildcard_input': ('fun _ -> 1', 'unlabelled variable parameters'),
    'missing_else': ('fun x -> if x < 1 then x', 'requires an else branch'),
    'function_value': ('fun x -> let f y = y in f', 'must be applied to all its arguments'),
    'function_arity': ('fun x -> let f y z = y+z in f x', 'expects 2 unlabelled arguments'),
    'function_label': ('fun x -> let f y = y in f ~y:x', 'expects 1 unlabelled argument'),
    'function_capture': ('fun x -> let f y = y+host in f x', 'free value host'),
    'recursive_function': ('fun x -> let rec f y = f y in f x', 'unsupported expression'),
    'anonymous_function': ('fun x -> (fun y -> y) x', 'unsupported expression'),
    'duplicate_binding': ('fun x -> let y = x and y = x in y', 'duplicate let binding name'),
    'integer_division': ('fun x -> x / 2l', 'Scone.i32'),
    'dynamic_axis': ('fun x -> sum ~axis:x x', 'nonnegative integer literal'),
    'negative_axis': ('fun x -> sum ~axis:(-1) x', 'nonnegative integer literal'),
    'integer_exp': ('exp 1l', 'Scone.i32'),
    'elementary_arity': ('fun x -> exp x x', 'unsupported call'),
    'dynamic_shape': ('fun x -> reshape ~shape:[|host|] x', 'shape must be an array of integer literals'),
    'missing_shape': ('fun x -> reshape x', 'a literal ~shape'),
    'list_axes': ('fun x -> transpose ~axes:[1;0] x', 'axes must be an array of integer literals'),
    'transpose_arity': ('fun x -> transpose x x', 'one operand'),
    'wide_integer': ('fun x -> x + 2147483648', 'outside signed i32 range'),
    'integer_suffix': ('fun x -> x + 1L', 'only unsuffixed decimal integers'),
    'hex_integer': ('fun x -> x + 0xff', 'signed decimal i32'),
    'qualified_call': ('fun x -> Float.sin x', 'unsupported expression'),
    'tensor_call': ('fun x -> x x', 'cannot be called as functions'),
    'integer_matmul': ('matmul 1l 1l', 'Scone.i32'),
    'mixed_float': ('fun x -> x + 1l + 1.0', 'Scone.i32'),
}
with tempfile.TemporaryDirectory(prefix='sconeml-ppx-') as directory:
    for name, (kernel, expected) in cases.items():
        path = pathlib.Path(directory) / (name + '.ml')
        path.write_text('let host = 1\nlet kernel = [%scone ' + kernel + ']\n')
        result = subprocess.run([a.ocamlc, '-I', a.cmi_dir, '-ppx',
            shlex.quote(a.driver) + ' -as-ppx', '-c', str(path)], text=True, capture_output=True)
        if result.returncode == 0 or expected not in result.stderr or path.name not in result.stderr or 'line 2' not in result.stderr:
            raise SystemExit(f'{name}: expected source-located rejection containing {expected!r}\n{result.stderr}')
print(f'PPX/type source-located rejection passed ({len(cases)} cases)')
