#!/usr/bin/env bash
set -euo pipefail
# The whole local validation of a commit in a copy of its sources, so that work can go on
# in this folder meanwhile. Parts that do not depend on each other run together.
if [[ "$#" -gt 2 || "${1:-}" == "--help" ]]; then
  printf 'usage: SCONEML_LEAN=FOLDER_OF_LEAN tools/validate-commit.sh [COMMIT] [WORK_DIR]\n'
  [[ "${1:-}" == "--help" ]] && exit 0 || exit 2
fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
task_commit="$(git -C "$task_root" rev-parse --verify "${1:-HEAD}^{commit}")"
task_work="${2:-$task_root/build-validation}"
if [[ ! -x "${SCONEML_LEAN:-}/bin/lake" ]]; then
  printf 'SCONEML_LEAN must name the folder of Lean 4.24.0: see docs/testing.md\n' >&2
  exit 2
fi
if [[ "$(uname -s)" == Darwin ]]; then
  task_preset=macos task_mode=--require-metal
else
  task_preset=linux task_mode=""
fi
if [[ -z "${SCONEML_JOBS:-}" ]]; then
  SCONEML_JOBS=$(($(getconf _NPROCESSORS_ONLN) - 2))
  [[ "$SCONEML_JOBS" -ge 1 ]] || SCONEML_JOBS=1
fi
export SCONEML_JOBS
# Answers of z3 are kept for all copies of the repository; see docs/testing.md.
if [[ "$(uname -s)" == Darwin ]]; then
  task_answers="$HOME/Library/Caches/sconeml/z3"
else
  task_answers="${XDG_CACHE_HOME:-$HOME/.cache}/sconeml/z3"
fi
task_answers="${SCONEML_Z3_CACHE:-$task_answers}"
if [[ "$task_answers" != none ]]; then
  mkdir -p "$task_answers"
  task_answers="$(cd "$task_answers" && pwd)"
fi

# The mark says that everything in the folder was made by this script.
if [[ -e "$task_work" && ! -e "$task_work/made-by-validate-commit" ]]; then
  printf '%s exists and was not made by this script\n' "$task_work" >&2
  exit 2
fi
mkdir -p "$task_work"
task_work="$(cd "$task_work" && pwd)"
: >"$task_work/made-by-validate-commit"
task_logs="$task_work/logs"
rm -rf "${task_work:?}/logs" "${task_work:?}/new"
mkdir -p "$task_logs" "$task_work/new" "$task_work/sources"
git -C "$task_root" archive "$task_commit" | tar -xf - -C "$task_work/new"
# An old build folder can hide a mistake in these files, so a change of them starts anew.
for task_file in CMakeLists.txt CMakePresets.json test/CMakeLists.txt; do
  if ! cmp -s "$task_work/new/$task_file" "$task_work/sources/$task_file"; then
    rm -rf "${task_work:?}/build" "${task_work:?}/consumer" "${task_work:?}/c-consumer"
  fi
done
# Files that did not change keep their times, so that builds are incremental.
rsync -rlpc --delete --exclude /proof/.lake --exclude _build "$task_work/new/" "$task_work/sources/"
rm -rf "${task_work:?}/new"
cd "$task_work/sources"
task_start="$SECONDS"

# Runs one part with its output in a file, and says how it ended. Inside of it a failed
# command does not end the script, so the functions below join their commands with &&.
part() {
  local name="$1" start="$SECONDS" status=0
  shift
  "$@" >"$task_logs/$name.log" 2>&1 || status="$?"
  if [[ "$status" -eq 0 ]]; then
    printf '%-14s passed in %s s\n' "$name" "$((SECONDS - start))"
  else
    printf '%-14s FAILED (status %s), see %s\n' "$name" "$status" "$task_logs/$name.log"
    : >"$task_logs/$name.failed"
  fi
}
finish_parts() {
  wait
  if compgen -G "$task_logs/*.failed" >/dev/null; then
    tail -n 40 "$(compgen -G "$task_logs/*.failed" | head -n 1 | sed 's/failed$/log/')"
    printf '\nfailed: commit %s\n' "$task_commit"
    exit 1
  fi
}
build() {
  { [[ -e "$task_work/build/build.ninja" || -e "$task_work/build/Makefile" ]] ||
    cmake --preset "$task_preset" -B "$task_work/build"; } &&
    cmake --build "$task_work/build" --parallel "$SCONEML_JOBS"
}
# Only these find the programs of Lean first: its clang cannot link OCaml and C++.
build_proof() { (cd proof && PATH="$SCONEML_LEAN/bin:$PATH" lake build); }
test_proof() {
  (cd proof && export PATH="$SCONEML_LEAN/bin:$PATH" &&
    printf '%s\0' test/*.lean | xargs -0 -P 4 -n 1 lake env lean)
}
consumer() {
  local options=() name value
  for name in CMAKE_BUILD_TYPE CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_OBJCXX_COMPILER \
    LLVM_DIR MLIR_DIR CMAKE_PREFIX_PATH; do
    value="$(sed -n "s/^$name:[^=]*=//p" "$task_work/build/CMakeCache.txt")"
    [[ -z "$value" ]] || options+=("-D$name=$value")
  done
  cmake -S examples/consumer -B "$task_work/consumer" "${options[@]}" &&
    cmake --build "$task_work/consumer" --target consumer --parallel "$SCONEML_JOBS" &&
    "$task_work/consumer/consumer"
}
c_consumer() {
  local library="$task_work/build/libsconeml.so"
  [[ "$task_preset" == linux ]] || library="$task_work/build/libsconeml.dylib"
  cmake -S examples/c-consumer -B "$task_work/c-consumer" \
    -DSCONEML_INCLUDE_DIR="$PWD/include" -DSCONEML_LIBRARY="$library" &&
    cmake --build "$task_work/c-consumer" &&
    "$task_work/c-consumer/c_consumer"
}
ocaml() {
  export SCONEML_METAL_CHECKER="$PWD/proof/.lake/build/bin/sconeml-proof"
  local run=()
  command -v dune >/dev/null || run=(opam exec --switch sconeml --)
  ${run[@]+"${run[@]}"} tools/validate-ocaml.sh "$task_work/build" ${task_mode:+"$task_mode"}
}

part build build &
part build-proof build_proof &
finish_parts
part consumer consumer &
part c-consumer c_consumer &
part proof test_proof &
part proof-check python3 proof/check.py &
finish_parts
if [[ "$task_answers" != none ]]; then
  # The cache may already stand before z3; it must not call itself.
  if [[ -n "${SCONEML_Z3:-}" && "${SCONEML_Z3##*/}" != solver_cache ]]; then
    export SCONEML_Z3_PROGRAM="$SCONEML_Z3"
  fi
  export SCONEML_Z3="$task_work/build/solver_cache" SCONEML_Z3_CACHE="$task_answers"
  # What no test has asked for in a month. The names are those that the cache gives.
  task_digest="$(printf '[0-9a-f]%.0s' {1..64})"
  find "$task_answers" -maxdepth 1 -type f -mtime +30 \
    \( -name "$task_digest" -o -name "version-$task_digest" \) -delete
fi
part validate tools/validate.sh "$task_work/build" ${task_mode:+"$task_mode"}
finish_parts
part validate-ocaml ocaml
finish_parts
printf '\nall passed in %s s: commit %s, tree %s\n' "$((SECONDS - task_start))" "$task_commit" \
  "$(git -C "$task_root" rev-parse "$task_commit^{tree}")"
