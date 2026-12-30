#!/usr/bin/env bash
set -euo pipefail
# Build the package for Apple silicon: a library and tool without LLVM dependencies.
if [[ "$#" -gt 2 || "${1:-}" == "--help" ]]; then
  printf 'usage: tools/package.sh [BUILD_DIR] [OUTPUT_DIR]\n'
  exit 0
fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
task_build="${1:-$task_root/build-package}"
task_output="${2:-$task_build}"
mkdir -p "$task_build" "$task_output"
task_build="$(cd "$task_build" && pwd)"
task_output="$(cd "$task_output" && pwd)"
task_llvm="${SCONEML_LLVM_PREFIX:-$(brew --prefix llvm@22)}"
task_zstd="${SCONEML_ZSTD_PREFIX:-$(brew --prefix zstd)}"
task_version="$(sed -n 's/.*TensorProgramVersion\[\] *= *"\(.*\)".*/\1/p' \
  "$task_root/src/tensor/TensorProgramAPI.h")"
[[ -n "$task_version" ]] || { printf 'cannot read the version\n' >&2; exit 1; }

# A package is compiled from nothing.
export CCACHE_DISABLE=1
cmake -S "$task_root" -B "$task_build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$task_llvm/bin/clang" \
  -DCMAKE_CXX_COMPILER="$task_llvm/bin/clang++" \
  -DCMAKE_OBJCXX_COMPILER="$task_llvm/bin/clang++" \
  -DLLVM_DIR="$task_llvm/lib/cmake/llvm" \
  -DMLIR_DIR="$task_llvm/lib/cmake/mlir" \
  -DCMAKE_PREFIX_PATH="$task_zstd" \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
  -DSCONEML_STATIC_LLVM=ON
cmake --build "$task_build" --target SconeMLCAPI sconeml --parallel "${SCONEML_JOBS:-3}"

# The folder below holds nothing but the output of this script.
task_name="sconeml-$task_version-macos-arm64"
task_stage="$task_build/package/$task_name"
rm -rf "$task_build/package"
mkdir -p "$task_stage"
cmake --install "$task_build" --prefix "$task_stage" --strip
codesign --force --sign - "$task_stage/lib/libsconeml.1.0.0.dylib" "$task_stage/bin/sconeml"

task_doc="$task_stage/share/doc/sconeml"
mkdir -p "$task_stage/lib/pkgconfig" "$task_doc/licenses" "$task_doc/examples/ocaml" \
  "$task_doc/examples/kernels" "$task_doc/examples/c" "$task_stage/ocaml"
cp "$task_root/LICENSE" "$task_doc/licenses/SconeML.txt"
cp "$task_llvm/LICENSE.TXT" "$task_doc/licenses/LLVM.txt"
cp "$task_zstd/LICENSE" "$task_doc/licenses/zstd.txt"
cp "$task_root/CHANGELOG.md" "$task_doc/"
# Ship the versioned checker sources, never local Lake build artifacts.
mkdir -p "$task_doc/proof"
cp -R "$task_root/proof/"{Main.lean,Scone.lean,Scone,lakefile.toml,lake-manifest.json,lean-toolchain,check.py} "$task_doc/proof/"
cp "$task_root/examples/c-consumer/"{CMakeLists.txt,main.c} "$task_doc/examples/c/"
cp "$task_root/examples/kernels/"*.{kernel,spec.json} "$task_doc/examples/kernels/"
cp "$task_root/examples/ocaml-consumer/"{dune,dune-project,main.ml,checked.ml} "$task_doc/examples/ocaml/"
cp -R "$task_root/bindings/ocaml/"{lib,ppx,files,dune-project} "$task_stage/ocaml/"
# opam versions sort 0.4.0~dev before 0.4.0.
sed "s/@VERSION@/$task_version/" "$task_root/packages/sconeml.pc" \
  > "$task_stage/lib/pkgconfig/sconeml.pc"
sed "s/@VERSION@/$task_version/" "$task_root/packages/README.md" > "$task_stage/README.md"
for task_file in libsconeml.opam sconeml.opam; do
  sed "s/@VERSION@/${task_version/-/~}/" "$task_root/packages/$task_file" \
    > "$task_stage/$task_file"
done

COPYFILE_DISABLE=1 tar --uid 0 --gid 0 --no-xattrs --options 'xz:compression-level=9' \
  -cJf "$task_output/$task_name.tar.xz" -C "$task_build/package" "$task_name"
(cd "$task_output" && shasum -a 256 "$task_name.tar.xz" | tee "$task_name.tar.xz.sha256")
ls -l "$task_output/$task_name.tar.xz" "$task_stage/lib/libsconeml.1.0.0.dylib"
