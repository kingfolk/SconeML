# Installing SconeML

[Releases](https://github.com/kingfolk/SconeML/releases) have a package for Macs with Apple
silicon and macOS 15 or later. It holds the C library, the command line tool and the OCaml
library. The parts of LLVM and MLIR that SconeML uses are inside, so neither they nor
Homebrew have to be installed. Everything else needs a [build from the
sources](tensor-program-cli.md#configure-and-build), also [Linux](tensor-program-cli.md#linux),
where programs and kernels run on the CPU only.

## OCaml

With opam and a switch with OCaml 5.4 or later:

```sh
opam pin add --no-action https://github.com/kingfolk/SconeML/releases/download/v0.11.0/sconeml-0.11.0-macos-arm64.tar.xz
opam install sconeml
```

This installs two packages from the archive: `libsconeml`, the compiled library with the
tool `sconeml`, and `sconeml`, the [binding](ocaml-binding.md) with its
[PPX](ocaml-ppx.md) and the reader for [model files](model-files.md). A Dune project then
needs no variables or flags:

```lisp
(executable
 (name main)
 (libraries sconeml)
 (preprocess (pps sconeml.ppx)))
```

The same two commands with the address of another version replace the installed one. Without
`--no-action` opam 2.6 stops when it replaces a version: it removes the old one, and then `cp` finds no files,
since both packages come from one archive. `opam install sconeml` completes such an installation.
`opam pin remove sconeml libsconeml` removes both packages and forgets the address.

### Optional verified plans

For [checked OCaml plans](verified-plans.md), the package includes the Lean
checker as source. With Lean 4.24.0 and Python 3, copy the sources to a
writable build directory and check them.

```sh
checker_dir="$(mktemp -d)"
cp -R "$(opam var lib)/libsconeml/share/doc/sconeml/proof" "$checker_dir/"
(cd "$checker_dir/proof" && lake build && python3 check.py)
echo "$checker_dir/proof/.lake/build/bin/sconeml-proof"
```

Supply that executable path as `~checker`. The package has [a program](../examples/ocaml-consumer/checked.ml)
to try it with. It runs a layer of a network in a checked plan and writes the evidence of the run to
a file, which the checker can read again without OCaml:

```sh
cp -R "$(opam var lib)/libsconeml/share/doc/sconeml/examples/ocaml" "$checker_dir/"
checker="$checker_dir/proof/.lake/build/bin/sconeml-proof"
(cd "$checker_dir/ocaml" && opam exec -- dune exec ./checked.exe -- "$checker" "$checker_dir/evidence")
xargs -0 "$checker" < "$checker_dir/evidence"
```

They print `Checked plan passed` and `queue accepted`.

## C and the command line

Compiling programs needs a C compiler, such as the Command Line Tools of Xcode
(`xcode-select --install`), and so does OCaml.

```sh
curl -LO https://github.com/kingfolk/SconeML/releases/download/v0.11.0/sconeml-0.11.0-macos-arm64.tar.xz
tar -xf sconeml-0.11.0-macos-arm64.tar.xz
cd sconeml-0.11.0-macos-arm64
bin/sconeml --capabilities
cc -Iinclude share/doc/sconeml/examples/c/main.c -Llib -lsconeml -Wl,-rpath,"$PWD/lib" -o example
./example
```

The folder can be moved. `lib/pkgconfig/sconeml.pc` gives the flags to pkg-config, and
CMake finds the library with `find_library` if `CMAKE_PREFIX_PATH` names the folder. See
the [C ABI](c-api.md) and the [tool](tensor-program-cli.md).

The files are not signed by Apple. If a browser downloaded the archive, macOS refuses to
load them until `xattr -dr com.apple.quarantine FOLDER` removes the mark. `curl` and opam
set none. The SHA-256 of the archive is next to it in the release.

Only the proofs about kernels need another program, z3 (`brew install z3`): the
[verification](kernel-verification.md) and [`sconeml check`](kernel-check.md).

## Checking the machine

SconeML can [test itself](self-test.md) on the GPU at hand:

```sh
sconeml --self-test
```

opam puts the tool on the path of the switch; in the folder above it is `bin/sconeml`.

## Making a package

GitHub makes the packages of [releases](releasing.md). The same scripts work on any Mac with
Apple silicon:

```sh
tools/package.sh build-package
export SCONEML_LEAN=/path/to/lean-4.24.0-darwin_aarch64
opam exec --set-switch --switch sconeml -- \
  tools/validate-package.sh build-package/sconeml-*-macos-arm64.tar.xz --require-metal
```

The first command needs LLVM 22 and zstd from Homebrew. It links their static archives
(`SCONEML_STATIC_LLVM`) and drops unused code. The archive has 9 MB with the formula
`llvm@22`, which GitHub uses. With version 22 of the formula `llvm`, which Homebrew builds
with profiles and link-time optimization, it has 17 MB, and 80 MB installed. The shared
libraries of LLVM and MLIR alone take 310 MB. The library exports only the C ABI, so another
LLVM in the same process does not meet this one.

The second command checks the archive without access to Homebrew and this checkout: which
libraries it needs, what it exports, the signatures, the command line tool, the C example
and all contracts of the C ABI, from a folder that was moved. It also installs the OCaml
library in a copy of the opam folder, where it replaces an older version, builds an independent
project with it and removes it again. OCaml itself comes from the switch. If `SCONEML_LEAN` names the folder of Lean 4.24.0, it
builds the checker as above, runs a checked plan, replays its evidence, and expects that the checker
rejects a changed one. Without this variable it says that it skipped this part.
