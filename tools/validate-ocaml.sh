#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
task_build="${1:-$task_root/build}"
task_mode="${2:-}"
if [[ "$#" -gt 2 || ( -n "$task_mode" && "$task_mode" != "--require-metal" ) ]]; then
  printf 'usage: tools/validate-ocaml.sh [BUILD_DIR] [--require-metal]\n' >&2
  exit 2
fi
# A complete run includes the checked plans, so it does not start without their checker.
if [[ -n "$task_mode" && ! -x "${SCONEML_METAL_CHECKER:-}" ]]; then
  printf '%s needs SCONEML_METAL_CHECKER, the path of a built sconeml-proof: see docs/testing.md\n' \
    "$task_mode" >&2
  exit 2
fi
task_build="$(cd "$task_build" && pwd)"
export SCONEML_INCLUDE_DIR="$task_root/include"
export SCONEML_LIBRARY_DIR="$task_build"
dune build --root "$task_root/bindings/ocaml" @all
task_tests="$task_root/bindings/ocaml/_build/default"
task_logs="$(mktemp -d "${TMPDIR:-/tmp}/sconeml-ocaml.XXXXXX")"
trap 'rm -rf "$task_logs"' EXIT

# Runs one named check, keeps its output together, and leaves a mark if it fails.
run_check() {
  local name="$1"
  shift
  if "$@" >"$task_logs/$name.log" 2>&1; then
    cat "$task_logs/$name.log"
  else
    printf 'FAILED %s (status %s)\n%s\n' "$name" "$?" "$(cat "$task_logs/$name.log")"
    : >"$task_logs/$name.failed"
  fi
}
finish_checks() {
  wait
  if compgen -G "$task_logs/*.failed" >/dev/null; then
    exit 1
  fi
}
run_contracts() {
  run_check "$1" "$task_tests/test/$1.exe" ${task_mode:+"$task_mode"}
}
run_diagnostics() {
  run_check "$1" python3 "$task_root/bindings/ocaml/test/$1.py" "${@:2}" \
    --cmi-dir "$task_tests/lib/.scone.objs/byte" --ocamlc "$(command -v ocamlc)"
}

# Compiler diagnostics and contracts do not depend on each other. Each group holds
# at most four of them, so that a machine with few cores is not overloaded.
run_contracts contracts &
run_contracts ppx_contracts &
run_contracts session_contracts &
run_contracts kernel_contracts &
finish_checks
run_contracts transformer_contracts &
run_contracts training_contracts &
run_contracts mixed_contracts &
run_contracts file_contracts &
finish_checks
run_contracts gpt2_contracts &
run_diagnostics check_types &
run_diagnostics check_ppx --driver "$task_tests/ppx/ppx_driver.exe" &
run_diagnostics check_kernels --driver "$task_tests/ppx/ppx_driver.exe" &
finish_checks
run_contracts programs_1_0 &
run_check check_interface python3 "$task_root/bindings/ocaml/test/check_interface.py" \
  --cmi-dir "$task_tests/lib/.scone.objs/byte" --files-cmi-dir "$task_tests/files/.safetensors.objs/byte" \
  --ocamlc "$(command -v ocamlc)" &
finish_checks
# The checker is built apart, see docs/verified-plans.md.
if [[ -n "${SCONEML_METAL_CHECKER:-}" ]]; then
  run_verified() {
    run_check "verified_contracts-$1" "$task_tests/test/verified_contracts.exe" \
      "$SCONEML_METAL_CHECKER" "$@" ${task_mode:+"$task_mode"}
  }
  run_verified sizes random f32-sums &
  run_verified programs-1 floats &
  run_verified programs-2 layer tiles &
  run_verified evidence sources generated &
  finish_checks
  run_check digits "$task_tests/test/digits_contracts.exe" "$SCONEML_METAL_CHECKER" ${task_mode:+"$task_mode"} &
  run_check trust python3 "$task_root/bindings/ocaml/test/check_trust.py" \
    --tests "$task_tests/test/trust_contracts.exe" "$SCONEML_METAL_CHECKER" \
    ${task_mode:+"$task_mode"}
  finish_checks
else
  printf 'SCONEML_METAL_CHECKER is not set, so no verified plan was checked\n'
fi
# These two watch commands and times of the device, so nothing runs beside them.
run_contracts device_contracts
run_contracts tune_contracts
# The published weights are no part of the repository.
run_check gpt2_check "$task_tests/test/gpt2_check.exe" ${SCONEML_GPT2_DIR:+"$SCONEML_GPT2_DIR"}
finish_checks

# A separate Dune project resolves installed public names, not private libraries.
task_install="$task_build/ocaml-install"
dune build --root "$task_root/bindings/ocaml" @install
dune install --root "$task_root/bindings/ocaml" --prefix "$task_install"
export OCAMLPATH="$task_install/lib${OCAMLPATH:+:$OCAMLPATH}"
dune exec --root "$task_root/examples/ocaml-consumer" --build-dir "$task_build/ocaml-consumer" \
  ./main.exe -- ${task_mode:+"$task_mode"}
# A checked plan, whose evidence is then checked again without OCaml.
if [[ -n "${SCONEML_METAL_CHECKER:-}" ]]; then
  dune exec --root "$task_root/examples/ocaml-consumer" --build-dir "$task_build/ocaml-consumer" \
    ./checked.exe -- "$SCONEML_METAL_CHECKER" "$task_logs/evidence"
  xargs -0 "$SCONEML_METAL_CHECKER" <"$task_logs/evidence"
fi
# So do the programs in the documents.
python3 "$task_root/bindings/ocaml/test/check_examples.py" --build "$task_build/ocaml-examples" \
  ${task_mode:+"$task_mode"} "$task_root"/*.md "$task_root"/docs/*.md
