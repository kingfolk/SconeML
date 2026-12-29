# SconeML @VERSION@ for Apple silicon

This package needs macOS 15 or later on an Apple silicon Mac. LLVM and MLIR do not have
to be installed: `lib/libsconeml.1.dylib` holds the parts that it uses.

- `bin/sconeml`: the command line tool. `sconeml check` proves kernels and needs the program z3
  (`brew install z3`).
- `include/sconeml.h`, `lib/` and `lib/pkgconfig/sconeml.pc`: the C library.
- `ocaml/`, `libsconeml.opam` and `sconeml.opam`: the OCaml library and PPX. Install them
  with `opam pin add --no-action` and the address of this archive, then `opam install sconeml`.
- `share/doc/sconeml/`: licenses, examples for C, OCaml and kernels, and the Lean
  sources of the optional plan checker. With Lean 4.24.0, run
  `(cd share/doc/sconeml/proof && lake build && python3 check.py)`.
  Pass the absolute path of `share/doc/sconeml/proof/.lake/build/bin/sconeml-proof`
  to `Scone.Verified.compile` as `~checker`. Keep the checker available for
  each run to check dispatch geometry, queue completion and buffer retirement.
  `examples/ocaml/checked.ml` there runs a checked plan and keeps its evidence.

The folder can be moved. From this folder, try:

```sh
bin/sconeml --capabilities
cc -Iinclude share/doc/sconeml/examples/c/main.c -Llib -lsconeml -Wl,-rpath,"$PWD/lib" -o example
./example
```

The files are not signed by Apple. If a browser downloaded the archive, macOS refuses to
load them until `xattr -dr com.apple.quarantine .` removes the mark. `curl` sets none.

The guides are at https://github.com/kingfolk/SconeML/tree/v@VERSION@/docs.
