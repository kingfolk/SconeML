#!/usr/bin/env python3
"""Compile failures establish the public OCaml type boundary."""
import argparse
import pathlib
import subprocess
import tempfile
p = argparse.ArgumentParser()
p.add_argument('--cmi-dir', required=True)
p.add_argument('--ocamlc', default='ocamlc')
a = p.parse_args()
cases = {
    'integer_matmul': ('let b = Scone.create Scone.I32 [||]\nlet x = Scone.i32 b 1l\nlet _ = Scone.matmul x x\n', ('Scone.i32', 'Scone.floating')),
    'mixed_add': ('let a = Scone.create Scone.I32 [||]\nlet b = Scone.create Scone.F32 [||]\nlet _ = Scone.add (Scone.i32 a 1l) (Scone.f32 b 1.)\n', ('Scone.i32', 'Scone.f32')),
    'owner_kind': ('let b = Scone.create Scone.I32 [||]\nlet _ = Scone.close_program b\n', ('Scone.builder', 'Scone.program')),
    'mixed_input': ('let b = Scone.create Scone.F32 [|"a",[|1|]|]\nlet p = Scone.finish (Scone.input b 0)\nlet _ = Scone.execute p [|"a", Scone.tensor_i32 ~shape:[|1|] [|1l|]|]\n', ('Scone.i32', 'Scone.f32')),
    'session_input': ('let b = Scone.create Scone.I32 [|"a",[|1|]|]\nlet p = Scone.finish (Scone.input b 0)\nlet s = Scone.Session.create p\nlet _ = Scone.Session.run s [|"a",Scone.tensor_f32 ~shape:[|1|] [|1.|]|]\n', ('Scone.i32', 'Scone.f32')),
    'session_owner': ('let b = Scone.create Scone.I32 [||]\nlet p = Scone.finish (Scone.i32 b 1l)\nlet s = Scone.Session.create p\nlet _ = Scone.close_program s\n', ('Scone.Session.t', 'Scone.program')),
    'device_input': ('let f (s : Scone.f32 Scone.Session.t) (t : Scone.i32 Scone.Device.t) = Scone.Session.launch s [|"a",t|]\n', ('Scone.i32', 'Scone.f32')),
    'device_host_tensor': ('let f (s : Scone.f32 Scone.Session.t) (t : Scone.f32 Scone.tensor) = Scone.Session.launch s [|"a",t|]\n', ('Scone.tensor', 'Scone.Device.t')),
    'device_buffer': ('let f (t : Scone.i32 Scone.Device.t) = Scone.Compute.Buffer.to_array Scone.Compute.F32 (Scone.Device.buffer t)\n', ('Scone.i32', 'Scone.f32')),
    'half_add': ('let f (a : Scone.f16 Scone.expr) (b : Scone.f32 Scone.expr) = Scone.add a b\n', ('Scone.f16', 'Scone.f32')),
    'integer_gradient': ('let f loss (i : Scone.i32 Scone.expr) = Scone.gradients loss [|i|]\n', ('Scone.i32', 'Scone.floating')),
    'untyped_input': ('let f (p : Scone.any Scone.program) (t : Scone.i32 Scone.tensor) = Scone.execute p [|"a",t|]\n', ('Scone.i32', 'Scone.any')),
    'device_unsigned': ('let f b : Scone.Compute.u32 Scone.Device.t = Scone.Device.create Scone.I32 ~shape:[|b|]\n', ('Scone.i32', 'u32')),

}
with tempfile.TemporaryDirectory(prefix='sconeml-types-') as directory:
    for name, (source, diagnostics) in cases.items():
        path = pathlib.Path(directory) / (name + '.ml')
        path.write_text(source)
        result = subprocess.run([a.ocamlc, '-I', a.cmi_dir, '-c', str(path)], text=True, capture_output=True)
        if result.returncode == 0 or not all(d in result.stderr for d in diagnostics):
            raise SystemExit(f'{name}: expected typed rejection\n{result.stderr}')
print('OCaml compile-time dtype and owner-kind rejection passed')
