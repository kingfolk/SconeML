#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
task_build="${1:-$task_root/build}"
task_mode="${2:-}"
if [[ "$#" -gt 2 || ( -n "$task_mode" && "$task_mode" != "--require-metal" ) ]]; then
  printf 'usage: tools/validate-ocaml.sh [BUILD_DIR] [--require-metal]\n' >&2
  exit 2
fi
task_build="$(cd "$task_build" && pwd)"
export SCONEML_INCLUDE_DIR="$task_root/include"
export SCONEML_LIBRARY_DIR="$task_build"
dune build --root "$task_root/bindings/ocaml" @all
if [[ -n "$task_mode" ]]; then
  dune exec --root "$task_root/bindings/ocaml" test/contracts.exe -- "$task_mode"
else
  dune exec --root "$task_root/bindings/ocaml" test/contracts.exe
fi
python3 "$task_root/bindings/ocaml/test/check_types.py" \
  --cmi-dir "$task_root/bindings/ocaml/_build/default/lib/.scone.objs/byte" \
  --ocamlc "$(command -v ocamlc)"
