#!/usr/bin/env bash
set -euo pipefail
# Check a package of tools/package.sh as a user without LLVM and Homebrew would use it.
if [[ "$#" -lt 1 || "$#" -gt 2 || "$1" == "--help" || "${2:---require-metal}" != "--require-metal" ]]; then
  printf 'usage: tools/validate-package.sh ARCHIVE [--require-metal]\n'
  [[ "${1:-}" == "--help" ]] && exit 0 || exit 2
fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
task_archive="$1"
task_mode="${2:-}"
task_folder="$(mktemp -d "${TMPDIR:-/tmp}/sconeml-package.XXXXXX")"
task_folder="$(cd "$task_folder" && pwd -P)"
task_server=""
finish() {
  if [[ -n "$task_server" ]]; then
    kill "$task_server" || true
    wait "$task_server" 2>/dev/null || true
  fi
  rm -rf "$task_folder"
}
trap finish EXIT
tar -xf "$task_archive" -C "$task_folder"
task_package="$(echo "$task_folder"/sconeml-*-macos-arm64)"
task_library="$task_package/lib/libsconeml.1.dylib"
fail() { printf 'package: %s\n' "$1" >&2; exit 1; }

for task_source in Main.lean Scone.lean $(cd "$task_root/proof" && ls Scone/*.lean) lakefile.toml lake-manifest.json lean-toolchain check.py; do
  cmp "$task_root/proof/$task_source" "$task_package/share/doc/sconeml/proof/$task_source"
done

# Only libraries of macOS, only the C ABI, and valid signatures.
for task_file in "$task_library" "$task_package/bin/sconeml"; do
  if otool -L "$task_file" | tail -n +2 |
    grep -v -E '^[[:space:]](/usr/lib/|/System/Library/|@rpath/libsconeml\.1\.dylib)'; then
    fail "$task_file needs other libraries"
  fi
  codesign --verify --strict "$task_file"
  [[ "$(vtool -show-build "$task_file" | awk '$1 == "minos" { print $2 }')" == "15.0" ]] ||
    fail "$task_file needs another version of macOS"
done
if nm -gU "$task_library" | awk '{ print $3 }' | grep -v '^_sconeml_'; then
  fail "the library exports more than the C ABI"
fi
grep -o 'sconeml_[a-z0-9_]*(' "$task_root/include/sconeml.h" | tr -d '(' | sort -u > "$task_folder/declared"
nm -gU "$task_library" | awk '{ print substr($3, 2) }' | sort -u > "$task_folder/exported"
[[ -z "$(comm -23 "$task_folder/declared" "$task_folder/exported")" ]] ||
  fail "the library misses functions: $(comm -23 "$task_folder/declared" "$task_folder/exported")"
if grep -r '@VERSION@' "$task_package" --include='*.opam' --include='*.pc' --include=README.md; then
  fail "a version is missing"
fi

# Neither Homebrew nor this checkout can be read from here on. Only the verification of
# kernels needs another program, z3, which its test gets as a copy.
cp -L "$(command -v z3)" "$task_folder/z3"
clean() {
  env -i HOME="$task_folder" TMPDIR="$task_folder" PATH=/usr/bin:/bin \
    SCONEML_Z3="$task_folder/z3" sandbox-exec -p "(version 1)
(allow default)
(deny file-read* (subpath \"/opt/homebrew\") (subpath \"/usr/local\") (subpath \"$task_root\"))" "$@"
}
if clean cat "$task_root/LICENSE" > "$task_folder/leak" 2>&1; then fail "the checkout is visible"; fi
# Move the package: no path may be fixed.
mv "$task_package" "$task_folder/moved"
task_package="$task_folder/moved"
clean "$task_package/bin/sconeml" --version
mkdir "$task_folder/tests"
cp "$task_root/test/runner/"CAPI*.c* "$task_root/test/runner/"C{LI,heckCommand}Checks.py "$task_folder/tests/"
cp "$task_package/share/doc/sconeml/examples/c/main.c" "$task_folder/tests/Example.c"
task_flags=(-O1 "-I$task_package/include" "-L$task_package/lib" -lsconeml "-Wl,-rpath,$task_package/lib")
clean cc "$task_folder/tests/Example.c" "${task_flags[@]}" -o "$task_folder/tests/Example"
clean "$task_folder/tests/Example"
clean python3 "$task_folder/tests/CLIChecks.py" --cli "$task_package/bin/sconeml" ${task_mode:+"$task_mode"}
clean python3 "$task_folder/tests/CheckCommandChecks.py" --cli "$task_package/bin/sconeml" \
  --examples "$task_package/share/doc/sconeml/examples/kernels"
for task_source in "$task_folder/tests/"CAPI*; do
  task_program="${task_source%.*}"
  case "$task_source" in
    *.c) clean cc -std=c11 "$task_source" "${task_flags[@]}" -o "$task_program" ;;
    *) clean c++ -std=c++20 "$task_source" "${task_flags[@]}" -o "$task_program" ;;
  esac
  clean "$task_program" ${task_mode:+"$task_mode"}
done

# The OCaml library, in a copy of the opam folder: the installation of the user stays as
# it is.
if [[ -n "${OPAMSWITCH:-}" ]]; then
  cp -Rc "$(opam var root)" "$task_folder/opam"
  export OPAMROOT="$task_folder/opam"
  unset OPAM_SWITCH_PREFIX SCONEML_INCLUDE_DIR SCONEML_LIBRARY_DIR
  # opam unpacks archives from web addresses, as in a release, but not from local files.
  mkdir "$task_folder/served"
  cp "$task_archive" "$task_folder/served/archive.tar.xz"
  # The same package as an older version, which the archive replaces.
  mkdir "$task_folder/older"
  cp -Rc "$task_package" "$task_folder/older/"
  sed -i '' 's/^version: .*/version: "0.0.1"/' "$task_folder/older/"*/*.opam
  tar -czf "$task_folder/served/older.tar.gz" -C "$task_folder/older" "$(basename "$task_package")"
  python3 -c 'import functools, http.server, sys
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=sys.argv[1])
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
print(server.server_port, flush=True)
server.serve_forever()' "$task_folder/served" > "$task_folder/port" 2> "$task_folder/server.log" &
  task_server="$!"
  while [[ ! -s "$task_folder/port" ]]; do
    kill -0 "$task_server" || fail "the local server does not start"
    sleep 0.1
  done
  # The commands of the install guide.
  for task_file in older.tar.gz archive.tar.xz; do
    { opam pin add -y --no-action "http://127.0.0.1:$(cat "$task_folder/port")/$task_file" &&
      opam install -y sconeml; } > "$task_folder/opam.log" 2>&1 ||
      { cat "$task_folder/opam.log"; fail "opam cannot install $task_file"; }
    task_version="$(sed -n 's/^version: "\(.*\)"$/\1/p' "$task_package/sconeml.opam")"
    [[ "$task_file" == archive.tar.xz ]] || task_version=0.0.1
    for task_name in sconeml libsconeml; do
      [[ "$(opam show --field=installed-version "$task_name")" == "$task_version" ]] ||
        fail "opam did not install version $task_version of $task_name"
    done
  done
  clean "$(opam var bin)/sconeml" --version
  cp -R "$(opam var lib)/libsconeml/share/doc/sconeml/examples/ocaml" "$task_folder/consumer"
  opam exec -- dune build --root "$task_folder/consumer" ./main.exe
  clean "$task_folder/consumer/_build/default/main.exe" ${task_mode:+"$task_mode"}
  # The checker from the sources in the package, as the install guide builds it, then a checked
  # plan, and its evidence once more. A changed one is rejected.
  if [[ -n "${SCONEML_LEAN:-}" ]]; then
    cp -R "$(opam var lib)/libsconeml/share/doc/sconeml/proof" "$task_folder/proof"
    clean env PATH="$SCONEML_LEAN/bin:/usr/bin:/bin" sh -c "cd '$task_folder/proof' && lake build" \
      > "$task_folder/lake.log" 2>&1 || { cat "$task_folder/lake.log"; fail "the checker cannot be built"; }
    clean python3 "$task_folder/proof/check.py"
    task_checker="$task_folder/proof/.lake/build/bin/sconeml-proof"
    opam exec -- dune build --root "$task_folder/consumer" ./checked.exe
    clean "$task_folder/consumer/_build/default/checked.exe" "$task_checker" "$task_folder/evidence"
    clean xargs -0 "$task_checker" < "$task_folder/evidence"
    python3 -c 'import sys
arguments = open(sys.argv[1], "rb").read().split(b"\0")
arguments[-2] = arguments[-2].replace(b"1", b"2", 1)
open(sys.argv[2], "wb").write(b"\0".join(arguments))' "$task_folder/evidence" "$task_folder/changed"
    if cmp -s "$task_folder/evidence" "$task_folder/changed" ||
      clean xargs -0 "$task_checker" < "$task_folder/changed"; then
      fail "the checker accepts changed evidence"
    fi
  else
    printf 'Skipped the checker: SCONEML_LEAN names no folder of Lean 4.24.0\n'
  fi
  opam remove -y sconeml libsconeml > "$task_folder/opam.log" 2>&1
  if [[ -e "$(opam var lib)/libsconeml" || -e "$(opam var bin)/sconeml" ]]; then
    fail "opam leaves files behind"
  fi
else
  printf 'Skipped the OCaml library: run this with opam exec --set-switch --switch SWITCH --\n'
fi
printf 'Package: %s passed\n' "$(basename "$task_archive")"
