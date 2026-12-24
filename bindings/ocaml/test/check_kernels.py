#!/usr/bin/env python3
"""Compile invalid let%kernel definitions; every diagnostic names the source line."""
import argparse
import concurrent.futures
import pathlib
import shlex
import subprocess
import tempfile
p = argparse.ArgumentParser()
p.add_argument('--driver', required=True)
p.add_argument('--cmi-dir', required=True)
p.add_argument('--ocamlc', default='ocamlc')
a = p.parse_args()
# Kernel bodies with parameters x : f32 input, y : f32 output, u : u32 output,
# n : u32 and the host parameter ~size.
bodies = {
    'valid': ('u.(0) <- [%comptime host] + min n 2', None),
    'capture': ('u.(0) <- host', 'use [%comptime host]'),
    'host_parameter': ('u.(0) <- size', 'size is a host value; use [%comptime size]'),
    'bare_axis': ('u.(0) <- global_id', 'use global_id.x, .y or .z'),
    'unknown_axis': ('u.(0) <- global_id.w', 'the axes are x, y and z'),
    'negative_u32': ('u.(0) <- -1', 'write i32 values as -1l'),
    'wide_u32': ('u.(0) <- 4294967296', 'outside the u32 range'),
    'long_suffix': ('u.(0) <- 1L', 'unsupported expression'),
    'write_input': ('x.(0) <- 1.0', '`write'),
    'atomic_input': ('atomic_add x 0 1.0', '`atomic'),
    'mixed_types': ('y.(0) <- n', 'Scone.f32'),
    'mixed_literal': ('y.(0) <- x.(0) * 2', 'Scone.f32'),
    'dotted_integer': ('u.(0) <- n +. n', 'Scone.f32'),
    'signed_index': ('y.(1l) <- 1.0', 'Scone.Compute.u32'),
    'integer_condition': ('if n then y.(0) <- 1.0', 'bool'),
    'missing_else': ('u.(0) <- (if n < 1 then 2)', 'needs an else branch'),
    'unused_value': ('n + 1; u.(0) <- 1', 'this value is not used'),
    'value_body': ('n', 'expected a statement'),
    'loop_value': ('u.(0) <- (while true do () done)', 'a loop has no value'),
    'barrier_value': ('u.(0) <- barrier ()', 'barrier has no value'),
    'barrier_argument': ('barrier 1', 'barrier has other arguments'),
    'requirement_value': ('u.(0) <- requires true', 'requires has no value'),
    'requirement_type': ('requires n', 'bool'),
    'requirement_statement': ('requires (atomic_add u 0 1 = n)', 'a requirement runs no statements'),
    'requirement_arity': ('requires true true', 'requires has other arguments'),
    'loose_ref': ('u.(0) <- !(ref 1)', 'only allowed as let r = ref'),
    'loose_shared': ('u.(0) <- (shared u32 4).(0)', 'only allowed as let a = shared'),
    'shared_count': ('let a = shared u32 n in a.(0) <- 1', 'an integer literal or [%comptime n]'),
    'shared_type': ('let a = shared f64 4 in a.(0) <- 1.', 'expected an element type'),
    'assign_immutable': ('let a = n in a := 1', 'Scone.Compute.var'),
    'recursive': ('let rec a = n in u.(0) <- a', 'no recursion'),
    'recursive_function': ('let rec f a = f a in u.(0) <- f n', 'no recursion'),
    'anonymous_function': ('u.(0) <- (fun a -> a) n', 'only a named function'),
    'function_value': ('ignore (fun a -> a)', 'must be bound by let'),
    'pattern': ('let {contents} = n in ()', 'a tuple of variables'),
    'arity': ('u.(0) <- min n', 'expected 2 unlabelled arguments'),
    'broadcast_lane': ('u.(0) <- subgroup_broadcast n n', 'an integer literal'),
    'comptime_type': ('u.(0) <- [%comptime (size : string)]', 'int, int32, float or bool'),
    'comptime_float': ('y.(0) <- [%comptime 1.5]', 'float'),
    'half_literal': ('y.(0) <- 1.5h', 'Scone.f32'),
    'half_suffix': ('y.(0) <- 1.5g', 'unsupported expression'),
    'scalar_component': ('y.(0) <- y.(0).x', 'Scone.Compute.vector'),
    'component_name': ('y.(0) <- (splat2 1.0).r', 'the components of a vector are x, y, z and w'),
    'missing_component': ('y.(0) <- (splat2 1.0).z', 'Scone.Compute.two'),
    'mixed_components': ('u.(0) <- (vec2 1 1.0).x', 'Scone.f32'),
    'mixed_widths': ('u.(0) <- (splat2 1 + splat4 1).x', 'Scone.Compute.two'),
    'vector_scalar': ('u.(0) <- (splat2 1 * 2).x', 'Scone.Compute.vector'),
    'vector_width': ('let a = shared f32x3 4 in a.(0) <- 1.', 'expected an element type'),
    'match': ('match n with _ -> ()', 'expected a statement'),
    'string': ('u.(0) <- "a"', 'unsupported expression'),
    'counter_call': ('for%comptime i = 0 to 1 do i () done', 'i is not a function'),
    'unused_binding': ('let a = n in ()', 'unused variable a'),
}
definitions = {
    'untyped_parameter': ('let%kernel k x = ()', 'needs a type'),
    'array_type': ('let%kernel k (x : f32 list) = ()', 'expected an element type'),
    'element_type': ('let%kernel k (x : float input) = ()', 'expected an element type'),
    'duplicate': ('let%kernel k (x : f32) (x : f32) = ()', 'duplicate kernel parameter'),
    'optional': ('let%kernel k ?(n = 1) (x : f32 input) = ()', 'cannot be optional'),
    'result': ('let%kernel k (x : f32) : f32 = x', 'returns unit'),
    'not_a_function': ('let%kernel k = 1', 'expected a function'),
    'recursive_kernel': ('let%kernel rec k (x : f32) = ()', 'no recursion'),
    'cube_value': ('let%cube k = 1', 'defines a function'),
    'cube_type': ('let%cube k (x : float) = x', 'expected an element type such as f32, bool or an array'),
    'launch_buffer': ('let%kernel k (x : f32 input) = ignore x.(0) let _ = fun c b ->'
                      ' Scone.Compute.launch (c : _ Scone.Compute.t) ~groups:(1,1,1) (b : Scone.i32 Scone.Compute.Buffer.t);'
                      ' c = Scone.Compute.compile k', 'Scone.f32'),
    'launch_scalar': ('let%kernel k (n : u32) = ignore n let _ ='
                      ' Scone.Compute.launch (Scone.Compute.compile k) ~groups:(1,1,1) 1.5', 'float'),
}
def check(directory, name, source, expected):
    path = pathlib.Path(directory) / (name + '.ml')
    path.write_text('let host = 1\n' + source + '\n')
    result = subprocess.run([a.ocamlc, '-I', a.cmi_dir, '-w', '+26+27-32', '-warn-error', '+a', '-ppx',
        shlex.quote(a.driver) + ' -as-ppx', '-c', str(path)], text=True, capture_output=True)
    # The compiler repeats the source line, which must not satisfy the check.
    message = ' '.join(' '.join(line for line in result.stderr.splitlines()
                                if not line.startswith('2 |')).split())
    if expected is None:
        return f'{name}: rejected\n{result.stderr}' if result.returncode else None
    if result.returncode == 0 or expected not in message or f'"{path}", line 2' not in message:
        return f'{name}: expected a source-located rejection containing {expected!r}\n{result.stderr}'
cases = {name: (f'let%kernel k ~size (x : f32 input) (y : f32 output) (u : u32 output) (n : u32) = '
                f'ignore [%comptime size]; ignore (x.(0) + y.(0)); ignore (u.(0) + n); {body}', expected)
         for name, (body, expected) in bodies.items()} | definitions
with tempfile.TemporaryDirectory(prefix='sconeml-kernels-') as directory:
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        failures = [f for f in pool.map(lambda c: check(directory, c[0], *c[1]), cases.items()) if f]
if failures:
    raise SystemExit('\n'.join(failures))
print(f'Kernel source-located rejection passed ({len(cases) - 1} cases)')
