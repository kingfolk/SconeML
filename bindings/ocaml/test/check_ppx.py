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
    'host_call': ('fun x -> sin x', 'expected of type float'),
    'unknown_call': ('fun x -> softmax x', 'Unbound value softmax'),
    'conditional': ('fun x -> if true then x else x', 'unsupported expression'),
    'recursive': ('fun x -> let rec y = x in y', 'unsupported expression'),
    'tuple_binding': ('fun x -> let (a,b) = x in a', 'Scone.expr'),
    'record_binding': ('fun x -> let {contents} = x in contents', 'expected a variable pattern'),
    'tuple_value': ('fun x -> (x,x) + x', 'Scone.expr'),
    'nested_results': ('fun x -> (x,(x,x))', 'Scone.expr'),
    'repeated_tuple_name': ('fun x -> let (a,a) = x,x in a', 'duplicate let binding name'),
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
    'tensor_axis': ('fun x -> sum ~axis:x x', 'expected of type int'),
    'reduction_label': ('fun x -> sum ~axes:1 x', 'sum expects one operand and optionally ~axis, ~keep'),
    'repeated_label': ('fun x -> sum ~axis:1 ~axis:0 x', 'sum expects one operand'),
    'integer_exp': ('exp 1l', 'Scone.i32'),
    'elementary_arity': ('fun x -> exp x x', 'wrong operands of exp'),
    'missing_shape': ('fun x -> reshape x', 'one operand and ~shape'),
    'list_axes': ('fun x -> transpose ~axes:[1;0] x', 'int array'),
    'missing_axis': ('fun x -> gather x x', 'two operands and ~axis'),
    'missing_indices': ('fun x -> gather ~axis:0 x', 'two operands and ~axis'),
    'missing_size': ('fun x -> scatter_add ~axis:0 x x', 'two operands and ~axis and ~size'),
    'gradient_arity': ('fun x -> grad x', 'a loss and a tensor or a tuple of tensors'),
    'gradient_label': ('fun x -> grad ~by:x x', 'a loss and a tensor or a tuple of tensors'),
    'gradient_expression': ('fun x -> grad (sum x) (x*2)', 'expects the names of tensors'),
    'gradient_nested': ('fun x -> grad (sum x) (x,(x,x))', 'expects the names of tensors'),
    'gradient_free': ('fun x -> grad (sum x) host', 'free value host'),
    'integer_gradient': ('grad 1l 1l', 'expects the names of tensors'),
    'gradient_dtype': ('fun x -> let y = 1l in grad y x', 'Scone.i32'),
    'concat_value': ('fun x -> concat ~axis:0 x', 'expects a list of tensors'),
    'tensor_range': ('fun x -> range x', 'expected of type int'),
    'host_name': ('fun x -> [%comptime let n = 2 in x + n]', 'n is a host value'),
    'host_branch': ('fun x -> [%comptime if x then x else x]', 'expected of type bool'),
    'comptime_type': ('fun x -> x + [%comptime 1.5]', 'expected of type int'),
    'comptime_float': ('fun x -> x + [%comptime (host : float)]', 'expected of type float'),
    'function_unit': ('let%tensor f () = 1', 'needs an unlabelled tensor parameter'),
    'function_unlabelled': ('let%tensor f ~x = 1', 'needs an unlabelled tensor parameter'),
    'function_value_tensor': ('let%tensor f = 1', 'defines a function'),
    'function_twice': ('let%tensor f (x,x) = x', 'duplicate parameter name'),
    'function_host': ('let%tensor f ~n x = x + n', 'n is a host value'),
    'transpose_arity': ('fun x -> transpose x x', 'one operand'),
    'wide_integer': ('fun x -> x + 2147483648', 'outside signed i32 range'),
    'integer_suffix': ('fun x -> x + 1L', 'only unsuffixed decimal integers'),
    'hex_integer': ('fun x -> x + 0xff', 'signed decimal i32'),
    'qualified_call': ('fun x -> Float.sin x', 'expected of type float'),
    'tensor_call': ('fun x -> x x', 'cannot be called as functions'),
    'integer_matmul': ('matmul 1l 1l', 'Scone.i32'),
    'verified_free': ('[%verified fun x -> x + host]', 'not a name of the program: host'),
    'verified_comptime': ('[%verified fun x -> x + [%comptime 1]]', 'a verified program consists of'),
    'verified_operation': ('[%verified fun x -> min x]', 'its own functions, not min'),
    'verified_gradients': ('[%verified fun x y -> let a,b,c = grad (sum (x*y)) (x,y) in a+b+c]', "expected of type 'c * 'd * 'e"),
    'verified_gradient_pattern': ('[%verified fun x y -> let a,(b,_) = grad (sum (x*y)) (x,y) in a+b]', 'binds single names'),
    'verified_gradient_term': ('[%verified fun x y -> let a,b = grad (sum (x*y)) (x,x+y) in a+b]', 'for its inputs by name'),
    'verified_gradient_one': ('[%verified fun x y -> let a,b = grad (sum (x*y)) x in a+b]', 'Scone.expr'),
    'verified_gradient_and': ('[%verified fun x y -> let a,b = grad (sum (x*y)) (x,y) and c = x in a+b+c]', 'binds single names'),
    'verified_gradient': ('[%verified fun x y -> x + grad (sum (x*y)) (x,y)]', 'Scone.expr'),
    'verified_gradient_free': ('[%verified fun x -> grad (sum x) host]', 'for its inputs by name'),
    'verified_half': ('[%verified fun x -> x + 1.0h]', 'a verified program consists of'),
    'verified_halfway': ('[%verified fun x -> x + 16777217.]', 'halfway between two f32 numbers'),
    'verified_huge': ('[%verified fun x -> x + 1e39]', 'finite and not subnormal'),
    'verified_subnormal': ('[%verified fun x -> x + 1e-40]', 'finite and not subnormal'),
    'verified_label': ('[%verified fun x -> let f a = a in f ~a:x]', 'no labelled arguments'),
    'verified_axis': ('[%verified fun x -> sum ~axis:(1-1) x]', 'expected ~axis with an integer literal'),
    'verified_keep': ('[%verified fun x -> sum ~keep:x x]', 'or ~keep with true or false'),
    'verified_axes': ('[%verified fun x -> transpose ~axes:[|1;1-1|] x]', 'expected an integer literal'),
    'verified_shape': ('[%verified fun x -> reshape ~shape:(dims x) x]', 'expected an array of integer literals'),
    'verified_view': ('[%verified fun x -> slice ~axis:0 x]', 'no labelled arguments'),
    'verified_typed': ('[%verified fun (x : i32) -> x]', 'untyped, unlabelled parameters'),
    'verified_tuple': ('[%verified fun x -> let (a,b) = x,x and c = x in a+b+c]', 'binds single names'),
    'verified_tuple_names': ('[%verified fun x -> let (a,b) = x,x,x in a+b]', "expected of type 'd * 'e"),
    'verified_tuple_value': ('[%verified fun x -> (x,x) + x]', 'Scone.expr'),
    'verified_tuple_nested': ('[%verified fun x -> x,(x,x)]', 'Scone.expr'),
    'verified_tuple_free': ('[%verified fun x -> x,host]', 'not a name of the program: host'),
    'verified_condition': ('[%verified fun x -> if x < 1 then x else 1]', 'a verified program consists of'),
    'verified_constant': ('[%verified 1]', 'a function of its inputs'),
    'verified_literal': ('[%verified fun x -> x + 2147483648]', 'outside signed i32 range'),
    'verified_hex': ('[%verified fun x -> x + 0xffffffff]', 'signed decimal i32 literal'),
    'verified_annotated': ('[%verified fun x -> let y : i32 = x in y]', 'a verified program consists of'),
    'verified_twice': ('[%verified fun x x -> x]', 'duplicate kernel input'),
    'mixed_float': ('fun x -> x + 1l + 1.0', 'Scone.i32'),
}
with tempfile.TemporaryDirectory(prefix='sconeml-ppx-') as directory:
    for name, (kernel, expected) in cases.items():
        path = pathlib.Path(directory) / (name + '.ml')
        body = 'let kernel = ' + kernel if kernel.startswith('[%') else kernel if kernel.startswith('let%') else 'let kernel = [%scone ' + kernel + ']'
        path.write_text('let host = 1\n' + body + '\n')
        result = subprocess.run([a.ocamlc, '-I', a.cmi_dir, '-ppx',
            shlex.quote(a.driver) + ' -as-ppx', '-c', str(path)], text=True, capture_output=True)
        diagnostic = ' '.join(result.stderr.split())
        if result.returncode == 0 or expected not in diagnostic or path.name not in result.stderr or 'line 2' not in result.stderr:
            raise SystemExit(f'{name}: expected source-located rejection containing {expected!r}\n{result.stderr}')
print(f'PPX/type source-located rejection passed ({len(cases)} cases)')
