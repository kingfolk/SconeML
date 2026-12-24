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

if [[ -n "$task_mode" ]]; then
  dune exec --root "$task_root/bindings/ocaml" test/ppx_contracts.exe -- "$task_mode"
else
  dune exec --root "$task_root/bindings/ocaml" test/ppx_contracts.exe
fi
python3 "$task_root/bindings/ocaml/test/check_ppx.py" \
  --driver "$task_root/bindings/ocaml/_build/default/ppx/ppx_driver.exe" \
  --cmi-dir "$task_root/bindings/ocaml/_build/default/lib/.scone.objs/byte" \
  --ocamlc "$(command -v ocamlc)"

if [[ -n "$task_mode" ]]; then
  dune exec --root "$task_root/bindings/ocaml" test/kernel_contracts.exe -- "$task_mode"
else
  dune exec --root "$task_root/bindings/ocaml" test/kernel_contracts.exe
fi
python3 "$task_root/bindings/ocaml/test/check_kernels.py" \
  --driver "$task_root/bindings/ocaml/_build/default/ppx/ppx_driver.exe" \
  --cmi-dir "$task_root/bindings/ocaml/_build/default/lib/.scone.objs/byte" \
  --ocamlc "$(command -v ocamlc)"

if [[ -n "$task_mode" ]]; then
  dune exec --root "$task_root/bindings/ocaml" test/session_contracts.exe -- "$task_mode"
else
  dune exec --root "$task_root/bindings/ocaml" test/session_contracts.exe
fi

if [[ -n "$task_mode" ]]; then
  dune exec --root "$task_root/bindings/ocaml" test/device_contracts.exe -- "$task_mode"
else
  dune exec --root "$task_root/bindings/ocaml" test/device_contracts.exe
fi

if [[ -n "$task_mode" ]]; then
  dune exec --root "$task_root/bindings/ocaml" test/tune_contracts.exe -- "$task_mode"
else
  dune exec --root "$task_root/bindings/ocaml" test/tune_contracts.exe
fi

if [[ -n "$task_mode" ]]; then
  dune exec --root "$task_root/bindings/ocaml" test/transformer_contracts.exe -- "$task_mode"
else
  dune exec --root "$task_root/bindings/ocaml" test/transformer_contracts.exe
fi

if [[ -n "$task_mode" ]]; then
  dune exec --root "$task_root/bindings/ocaml" test/training_contracts.exe -- "$task_mode"
else
  dune exec --root "$task_root/bindings/ocaml" test/training_contracts.exe
fi

if [[ -n "$task_mode" ]]; then
  dune exec --root "$task_root/bindings/ocaml" test/mixed_contracts.exe -- "$task_mode"
else
  dune exec --root "$task_root/bindings/ocaml" test/mixed_contracts.exe
fi

for task_test in file_contracts gpt2_contracts; do
  if [[ -n "$task_mode" ]]; then
    dune exec --root "$task_root/bindings/ocaml" "test/$task_test.exe" -- "$task_mode"
  else
    dune exec --root "$task_root/bindings/ocaml" "test/$task_test.exe"
  fi
done
# The published weights are no part of the repository.
dune exec --root "$task_root/bindings/ocaml" test/gpt2_check.exe -- ${SCONEML_GPT2_DIR:+"$SCONEML_GPT2_DIR"}

# A separate Dune project resolves installed public names, not private libraries.
task_install="$task_build/ocaml-install"
dune build --root "$task_root/bindings/ocaml" @install
dune install --root "$task_root/bindings/ocaml" --prefix "$task_install"
if [[ -n "$task_mode" ]]; then
  OCAMLPATH="$task_install/lib${OCAMLPATH:+:$OCAMLPATH}" dune exec \
    --root "$task_root/examples/ocaml-consumer" --build-dir "$task_build/ocaml-consumer" \
    ./main.exe -- "$task_mode"
else
  OCAMLPATH="$task_install/lib${OCAMLPATH:+:$OCAMLPATH}" dune exec \
    --root "$task_root/examples/ocaml-consumer" --build-dir "$task_build/ocaml-consumer" ./main.exe
fi
